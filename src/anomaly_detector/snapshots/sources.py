"""Sources a snapshot can be collected from.

A Source lists tables, reports each table's schema and profiles its columns per day.
DuckDB, Postgres and Snowflake all accept the same profiling SQL (COUNT DISTINCT,
percentile_cont ... WITHIN GROUP, CAST to DOUBLE PRECISION and DATE), so SqlSource holds it and
each subclass only says how to run a query.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

QUANTILES = {"p05": 0.05, "p25": 0.25, "p50": 0.5, "p75": 0.75, "p95": 0.95}
NUMERIC_TYPES = {
    "TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
    "UINTEGER", "UBIGINT", "UHUGEINT", "INT2", "INT4", "INT8", "FLOAT4", "FLOAT8", "FLOAT",
    "REAL", "DOUBLE", "DOUBLE PRECISION", "DECIMAL", "NUMERIC", "NUMBER",
}  # fmt: skip


def is_numeric(data_type: str) -> bool:
    return data_type.upper().split("(")[0].strip() in NUMERIC_TYPES


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool
    ordinal: int

    @property
    def numeric(self) -> bool:
        return is_numeric(self.data_type)


class Source(ABC):
    name: str
    # True only where a column keeps its ordinal for life and dropped ordinals are never reused,
    # so a shared ordinal is evidence of a rename.
    stable_ordinals: bool = False

    @abstractmethod
    def tables(self) -> list[str]: ...

    @abstractmethod
    def schema(self, table: str) -> list[Column]: ...

    @abstractmethod
    def profile(
        self, table: str, columns: list[Column], date_column: str | None, start: date, end: date
    ) -> list[dict]:
        """One dict per (day, column) with row_count, null_count, distinct_count and p05..p95.

        Days in [start, end] with no rows are absent. With date_column=None the whole table is
        profiled as a single partition dated `end`.
        """


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class SqlSource(Source):
    def __init__(self, name: str, schema_name: str):
        self.name = name
        self.schema_name = schema_name

    @abstractmethod
    def fetchall(self, sql: str) -> list[tuple]: ...

    def tables(self) -> list[str]:
        rows = self.fetchall(
            "SELECT table_name FROM information_schema.tables "
            f"WHERE table_schema = {literal(self.schema_name)} AND table_type = 'BASE TABLE' "
            "ORDER BY table_name"
        )
        return [r[0] for r in rows]

    def schema(self, table: str) -> list[Column]:
        rows = self.fetchall(
            "SELECT column_name, data_type, is_nullable, ordinal_position "
            "FROM information_schema.columns "
            f"WHERE table_schema = {literal(self.schema_name)} AND table_name = {literal(table)} "
            "ORDER BY ordinal_position"
        )
        return [Column(n, t, nullable == "YES", int(pos)) for n, t, nullable, pos in rows]

    def table_sql(self, table: str) -> str:
        return f"{quote(self.schema_name)}.{quote(table)}"

    def column_sql(self, table: str, column: Column) -> str:
        return quote(column.name)

    def profile(
        self, table: str, columns: list[Column], date_column: str | None, start: date, end: date
    ) -> list[dict]:
        selects = ["COUNT(*)"]
        for col in columns:
            expr = self.column_sql(table, col)
            selects += [f"COUNT({expr})", f"COUNT(DISTINCT {expr})"]
            if col.numeric:
                selects += [
                    f"percentile_cont({q}) WITHIN GROUP (ORDER BY CAST({expr} AS DOUBLE PRECISION))"
                    for q in QUANTILES.values()
                ]
        sql = f"SELECT {', '.join(selects)} FROM {self.table_sql(table)}"
        if date_column is None:
            rows = [(end, *row) for row in self.fetchall(sql)]
        else:
            day = f"CAST({quote(date_column)} AS DATE)"
            sql = sql.replace("SELECT ", f"SELECT {day}, ", 1)
            sql += (
                f" WHERE {day} BETWEEN CAST({literal(start.isoformat())} AS DATE)"
                f" AND CAST({literal(end.isoformat())} AS DATE) GROUP BY 1 ORDER BY 1"
            )
            rows = self.fetchall(sql)
        return [rec for row in rows for rec in _unpack(row, columns)]


def _unpack(row: tuple, columns: list[Column]) -> list[dict]:
    day, row_count, *values = row
    out, i = [], 0
    for col in columns:
        non_null, distinct = values[i], values[i + 1]
        i += 2
        quantiles = dict.fromkeys(QUANTILES)
        if col.numeric:
            for key, v in zip(QUANTILES, values[i : i + len(QUANTILES)], strict=True):
                quantiles[key] = None if v is None else float(v)
            i += len(QUANTILES)
        out.append(
            {
                "partition_date": day,
                "column_name": col.name,
                "row_count": int(row_count),
                "null_count": int(row_count) - int(non_null),
                "distinct_count": int(distinct),
                **quantiles,
            }
        )
    return out


class DuckDBSource(SqlSource):
    def __init__(self, con, schema_name: str = "main", name: str = "duckdb"):
        super().__init__(name, schema_name)
        self.con = con

    def fetchall(self, sql: str) -> list[tuple]:
        return self.con.execute(sql).fetchall()


class PostgresSource(SqlSource):
    """`conn` is a psycopg 3 connection; open it with autocommit=True for read-only probes.

    information_schema.columns.ordinal_position is pg_attribute.attnum: dropping a column leaves
    a gap and new columns get a fresh number. DuckDB instead renumbers after DROP COLUMN, so a
    newly added column can take a dropped column's position.
    """

    stable_ordinals = True

    def __init__(self, conn, schema_name: str = "public", name: str = "postgres"):
        super().__init__(name, schema_name)
        self.conn = conn

    def fetchall(self, sql: str) -> list[tuple]:
        with self.conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchall()


class SnowflakeSource(SqlSource):
    """Optional adapter. `conn` comes from snowflake.connector.connect (the `snowflake` extra).

    Snowflake stores unquoted identifiers in upper case, so pass `schema_name` as it appears in
    INFORMATION_SCHEMA; column names are always quoted exactly as `schema()` reports them.
    """

    def __init__(self, conn, schema_name: str, name: str = "snowflake"):
        super().__init__(name, schema_name)
        self.conn = conn

    def fetchall(self, sql: str) -> list[tuple]:
        cur = self.conn.cursor()
        try:
            cur.execute(sql)
            return cur.fetchall()
        finally:
            cur.close()
