"""Diff a table's current schema against its last approved schema.

Reports added, removed and retyped columns, and pairs a removed column with an added column of
the same type as a *possible* rename when their stats look alike or, for sources with stable
ordinals (Postgres), when they share an ordinal position. DuckDB renumbers ordinals after
DROP COLUMN, so there a shared ordinal is not evidence. Column names are deliberately not
compared: a rename can be to any name. This module only detects and describes drift; approving
a new schema is a separate, human step.
"""

from dataclasses import dataclass

from .sources import Column

STAT_KEYS = ("p25", "p50", "p75")


@dataclass(frozen=True)
class DriftEvent:
    table: str
    kind: str  # added | removed | retyped | renamed
    column: str  # current name; the old name for removed columns
    old_name: str | None = None
    new_name: str | None = None
    old_type: str | None = None
    new_type: str | None = None
    certainty: str = "certain"  # renames are always "possible"
    evidence: str = ""


def _missing(value) -> bool:
    return value is None or value != value  # NaN is the only value not equal to itself


def stats_similar(old: dict | None, new: dict | None) -> bool:
    """Same null rate (±5 pts), uniqueness (±0.1) and, if numeric, quartiles within half an IQR.

    The IQR scale keeps the quartile test meaningful for values near zero, where a relative
    tolerance fails on ordinary day-to-day sampling noise.
    """
    if not old or not new or not old["row_count"] or not new["row_count"]:
        return False
    if abs(old["null_pct"] - new["null_pct"]) > 0.05:
        return False

    def uniqueness(s):
        non_null = s["row_count"] - s["null_count"]
        return s["distinct_count"] / non_null if non_null else 0.0

    if abs(uniqueness(old) - uniqueness(new)) > 0.1:
        return False
    numeric_old, numeric_new = not _missing(old.get("p50")), not _missing(new.get("p50"))
    if numeric_old != numeric_new:
        return False
    if not numeric_old:
        return True
    scale = max(old["p75"] - old["p25"], new["p75"] - new["p25"], 1e-9)
    return all(abs(old[k] - new[k]) <= 0.5 * scale for k in STAT_KEYS)


def diff_schema(
    table: str,
    approved: list[Column],
    current: list[Column],
    approved_stats: dict[str, dict] | None = None,
    current_stats: dict[str, dict] | None = None,
    use_ordinals: bool = False,
) -> list[DriftEvent]:
    """`approved_stats` are the latest stats seen for approved columns, keyed by column name."""
    approved_stats, current_stats = approved_stats or {}, current_stats or {}
    old = {c.name: c for c in approved}
    new = {c.name: c for c in current}
    removed = [c for name, c in old.items() if name not in new]
    added = [c for name, c in new.items() if name not in old]

    candidates = []
    for r in removed:
        for a in added:
            if r.data_type != a.data_type:
                continue
            same_slot = use_ordinals and r.ordinal == a.ordinal
            similar = stats_similar(approved_stats.get(r.name), current_stats.get(a.name))
            if same_slot or similar:
                candidates.append((-(same_slot + similar), r.ordinal, r, a, same_slot, similar))
    renames, paired = [], set()
    for *_, r, a, same_slot, similar in sorted(candidates, key=lambda c: c[:2]):
        if r.name in paired or a.name in paired:
            continue
        paired |= {r.name, a.name}
        evidence = ", ".join(
            reason
            for reason, hit in (("same ordinal position", same_slot), ("similar stats", similar))
            if hit
        )
        renames.append(
            DriftEvent(
                table, "renamed", a.name, old_name=r.name, new_name=a.name,
                old_type=r.data_type, new_type=a.data_type, certainty="possible",
                evidence=f"same type {a.data_type}; {evidence}",
            )
        )  # fmt: skip

    events = [
        DriftEvent(table, "removed", c.name, old_name=c.name, old_type=c.data_type)
        for c in removed
        if c.name not in paired
    ]
    events += [
        DriftEvent(table, "added", c.name, new_name=c.name, new_type=c.data_type)
        for c in added
        if c.name not in paired
    ]
    events += [
        DriftEvent(table, "retyped", name, old_type=old[name].data_type, new_type=c.data_type)
        for name, c in new.items()
        if name in old and old[name].data_type != c.data_type
    ]
    return renames + events
