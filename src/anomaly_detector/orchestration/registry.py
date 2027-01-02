"""Model registry for detector configurations, in SQLite. Aliases move only by human approval.

A "model" here is a detector configuration (the alert thresholds) with the metrics it scored on
labeled synthetic warehouses. The detectors refit from each table's own history on every run,
so there is no trained artifact to store; a version is a small JSON config plus its metrics.

Both tables are insert-only. The current version behind an alias (e.g. "champion") is the latest
alias_log row for it. `set_alias` is the only way to add one, and it requires the sequence number
of a decision that a person approved with a token, on a promote_model proposal naming exactly
this model, version and alias; each decision can move an alias once.
"""

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from ..anomaly.thresholds import Thresholds
from ..approvals.queue import ApprovalQueue, _ts, utcnow

MODEL = "anomaly-thresholds"
CHAMPION = "champion"

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_versions (
    name       TEXT NOT NULL,
    version    INTEGER NOT NULL,
    config     TEXT NOT NULL,
    metrics    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    note       TEXT NOT NULL,
    PRIMARY KEY (name, version)
);
CREATE TABLE IF NOT EXISTS alias_log (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    alias        TEXT NOT NULL,
    version      INTEGER NOT NULL,
    set_at       TEXT NOT NULL,
    set_by       TEXT NOT NULL,
    reason       TEXT NOT NULL,
    decision_seq INTEGER NOT NULL UNIQUE,
    FOREIGN KEY (name, version) REFERENCES model_versions (name, version)
);
""" + "\n".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op} BEFORE {op.upper()} ON {t} "
    f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;"
    for t in ("model_versions", "alias_log")
    for op in ("update", "delete")
)


class NotApproved(Exception):
    pass


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        try:
            if con.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise RuntimeError(f"could not enable WAL on {self.path}")
            con.executescript(SCHEMA)
        finally:
            con.close()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def _write(self, sql_fn):
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            try:
                result = sql_fn(con)
                con.execute("COMMIT")
                return result
            except BaseException:
                con.execute("ROLLBACK")
                raise
        finally:
            con.close()

    def register(
        self,
        config: dict,
        metrics: dict,
        by: str,
        note: str = "",
        name: str = MODEL,
        now: datetime | None = None,
    ) -> int:
        """Record a new version; registering never moves an alias."""
        now = now or utcnow()

        def insert(con):
            version = con.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM model_versions WHERE name = ?", (name,)
            ).fetchone()[0]
            con.execute(
                "INSERT INTO model_versions VALUES (?, ?, ?, ?, ?, ?, ?)",
                (name, version, json.dumps(config), json.dumps(metrics), _ts(now), by, note),
            )
            return version

        return self._write(insert)

    def version(self, version: int, name: str = MODEL) -> dict | None:
        con = self._connect()
        try:
            row = con.execute(
                "SELECT * FROM model_versions WHERE name = ? AND version = ?", (name, version)
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return {
            **dict(row),
            "config": json.loads(row["config"]),
            "metrics": json.loads(row["metrics"]),
        }

    def alias(self, alias: str = CHAMPION, name: str = MODEL) -> dict | None:
        """The version an alias currently points to, with who set it and why."""
        con = self._connect()
        try:
            row = con.execute(
                "SELECT * FROM alias_log WHERE name = ? AND alias = ? ORDER BY seq DESC LIMIT 1",
                (name, alias),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return {**self.version(row["version"], name), "alias": dict(row)}

    def alias_history(self, name: str = MODEL) -> list[dict]:
        con = self._connect()
        try:
            rows = con.execute("SELECT * FROM alias_log WHERE name = ? ORDER BY seq", (name,))
            return [dict(r) for r in rows]
        finally:
            con.close()

    def set_alias(self, queue: ApprovalQueue, decision_seq: int, now: datetime | None = None):
        """Point an alias at a version, as approved by a person in decision `decision_seq`."""
        now = now or utcnow()
        approval = queue.human_approval(decision_seq, now)
        if approval is None or approval["action"] != "promote_model":
            raise NotApproved(f"decision {decision_seq} is not a person's approval to promote")
        d = approval["details"]
        name, alias, version = d["name"], d["alias"], int(d["version"])
        if self.version(version, name) is None:
            raise NotApproved(f"{name} has no version {version}")

        def insert(con):
            con.execute(
                "INSERT INTO alias_log (name, alias, version, set_at, set_by, reason, decision_seq)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    name,
                    alias,
                    version,
                    _ts(now),
                    approval["actor"],
                    approval["reason"],
                    decision_seq,
                ),
            )

        try:
            self._write(insert)
        except sqlite3.IntegrityError as e:
            raise NotApproved(f"decision {decision_seq} was already applied ({e})") from None
        return {"name": name, "alias": alias, "version": version, "set_by": approval["actor"]}


def champion_thresholds(registry: Registry | None) -> tuple[Thresholds, int | None]:
    """The champion's thresholds and version, or the defaults (version None) if none is set."""
    champ = registry.alias() if registry else None
    if champ is None:
        return Thresholds(), None
    return Thresholds(**champ["config"]), champ["version"]


def thresholds_config(th: Thresholds) -> dict:
    return asdict(th)
