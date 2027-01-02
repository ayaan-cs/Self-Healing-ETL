"""SQLite (WAL) approval queue with an append-only decision log.

A proposal is pending until it gets exactly one decision: approved, rejected, expired or
superseded. Both tables are insert-only (triggers abort UPDATE and DELETE), a proposal can hold
at most one decision, and a token id can appear on at most one decision, so a decision can never
be changed, removed, duplicated or replayed. Expiry and supersession are recorded as decisions
by "system" with the reason, so the log alone answers who decided, when and why.

Every write runs in its own BEGIN IMMEDIATE transaction on a fresh connection, so API threads and
other processes can share one database file.
"""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

SOURCES = ("drift", "anomaly")
STATES = ("pending", "approved", "rejected", "expired", "superseded")
DEFAULT_EXPIRY = timedelta(days=7)
SYSTEM = "system"

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    source      TEXT NOT NULL CHECK (source IN ('drift', 'anomaly')),
    source_ref  TEXT NOT NULL,
    subject     TEXT NOT NULL,
    table_name  TEXT NOT NULL,
    action      TEXT NOT NULL,
    summary     TEXT NOT NULL,
    details     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    UNIQUE (source, source_ref)
);
CREATE TABLE IF NOT EXISTS decisions (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    proposal_id TEXT NOT NULL UNIQUE REFERENCES proposals (proposal_id),
    state       TEXT NOT NULL CHECK (state IN ('approved', 'rejected', 'expired', 'superseded')),
    actor       TEXT NOT NULL CHECK (length(trim(actor)) > 0),
    decided_at  TEXT NOT NULL,
    reason      TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    token_id    TEXT UNIQUE
);
CREATE INDEX IF NOT EXISTS proposals_subject ON proposals (subject);
CREATE INDEX IF NOT EXISTS proposals_expires ON proposals (expires_at);
"""
APPEND_ONLY = [
    f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op} BEFORE {op.upper()} ON {table} "
    f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"
    for table in ("proposals", "decisions")
    for op in ("update", "delete")
]

SELECT = """
SELECT p.proposal_id, p.source, p.source_ref, p.subject, p.table_name, p.action, p.summary,
       p.details, p.created_at, p.expires_at, COALESCE(d.state, 'pending') AS state,
       d.actor, d.decided_at, d.reason, d.token_id
FROM proposals p LEFT JOIN decisions d USING (proposal_id)
"""


class QueueError(Exception):
    pass


class UnknownProposal(QueueError):
    pass


class NotPending(QueueError):
    def __init__(self, proposal_id: str, state: str):
        super().__init__(f"proposal {proposal_id} is {state}, not pending")
        self.state = state


class TokenAlreadyUsed(QueueError):
    pass


@dataclass(frozen=True)
class NewProposal:
    source: str  # drift | anomaly
    source_ref: str  # identifies the proposal in its source; re-adding it is a no-op
    subject: str  # a newer proposal on the same subject supersedes a pending older one
    table: str
    action: str  # what an approval would authorize a later flow to do; nothing runs here
    summary: str
    details: dict


def utcnow() -> datetime:
    return datetime.now(UTC)


def _ts(t: datetime) -> str:
    if t.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return t.astimezone(UTC).isoformat(timespec="microseconds")


class ApprovalQueue:
    def __init__(self, path: Path, expire_after: timedelta = DEFAULT_EXPIRY):
        if expire_after <= timedelta(0):
            raise ValueError("expire_after must be positive")
        self.path = Path(path)
        self.expire_after = expire_after
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        try:
            mode = con.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if mode != "wal":
                raise RuntimeError(f"could not enable WAL on {self.path} (got {mode!r})")
            con.executescript(SCHEMA + "\n".join(APPEND_ONLY))
        finally:
            con.close()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    @contextmanager
    def _tx(self, now: datetime) -> Iterator[sqlite3.Connection]:
        """A write transaction that first records expiry of every overdue pending proposal."""
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            try:
                self._expire_due(con, now)
                yield con
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        finally:
            con.close()

    def _expire_due(self, con: sqlite3.Connection, now: datetime) -> None:
        con.execute(
            "INSERT INTO decisions (proposal_id, state, actor, decided_at, reason) "
            "SELECT p.proposal_id, 'expired', ?, p.expires_at, "
            "       'no decision before ' || p.expires_at "
            "FROM proposals p LEFT JOIN decisions d USING (proposal_id) "
            "WHERE d.proposal_id IS NULL AND p.expires_at <= ? ORDER BY p.rowid",
            (SYSTEM, _ts(now)),
        )

    def add(self, proposal: NewProposal, now: datetime | None = None) -> str | None:
        """Record a proposal; returns its id, or None if it was already recorded."""
        if proposal.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        now = now or utcnow()
        pid = hashlib.sha256(f"{proposal.source}\0{proposal.source_ref}".encode()).hexdigest()
        pid = pid[:16]
        with self._tx(now) as con:
            inserted = con.execute(
                "INSERT OR IGNORE INTO proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    proposal.source,
                    proposal.source_ref,
                    proposal.subject,
                    proposal.table,
                    proposal.action,
                    proposal.summary,
                    json.dumps(proposal.details, sort_keys=True, default=str),
                    _ts(now),
                    _ts(now + self.expire_after),
                ),
            ).rowcount
            if not inserted:
                return None
            con.execute(
                "INSERT INTO decisions (proposal_id, state, actor, decided_at, reason) "
                "SELECT p.proposal_id, 'superseded', ?, ?, 'superseded by ' || ? "
                "FROM proposals p LEFT JOIN decisions d USING (proposal_id) "
                "WHERE d.proposal_id IS NULL AND p.subject = ? AND p.proposal_id != ?",
                (SYSTEM, _ts(now), pid, proposal.subject, pid),
            )
        return pid

    def decide(
        self,
        proposal_id: str,
        state: str,
        actor: str,
        reason: str,
        token_id: str,
        now: datetime | None = None,
    ) -> dict:
        """Record a person's approval or rejection of a pending proposal. Runs nothing."""
        if state not in ("approved", "rejected"):
            raise ValueError("a person can only approve or reject")
        now = now or utcnow()
        with self._tx(now) as con:
            if con.execute("SELECT 1 FROM decisions WHERE token_id = ?", (token_id,)).fetchone():
                raise TokenAlreadyUsed(token_id)
            row = con.execute(SELECT + "WHERE p.proposal_id = ?", (proposal_id,)).fetchone()
            if row is None:
                raise UnknownProposal(proposal_id)
            if row["state"] != "pending":
                raise NotPending(proposal_id, row["state"])
            con.execute(
                "INSERT INTO decisions (proposal_id, state, actor, decided_at, reason, token_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (proposal_id, state, actor, _ts(now), reason, token_id),
            )
            return dict(
                con.execute("SELECT * FROM decisions WHERE proposal_id = ?", (proposal_id,))
                .fetchone()
            )  # fmt: skip

    def get(self, proposal_id: str, now: datetime | None = None) -> dict | None:
        with self._tx(now or utcnow()) as con:
            row = con.execute(SELECT + "WHERE p.proposal_id = ?", (proposal_id,)).fetchone()
        return None if row is None else _proposal(row)

    def list_proposals(
        self, state: str | None = None, limit: int = 100, now: datetime | None = None
    ) -> list[dict]:
        if state is not None and state not in STATES:
            raise ValueError(f"state must be one of {STATES}")
        with self._tx(now or utcnow()) as con:
            rows = con.execute(
                SELECT + "WHERE ? IS NULL OR COALESCE(d.state, 'pending') = ? "
                "ORDER BY p.rowid LIMIT ?",
                (state, state, limit),
            ).fetchall()
        return [_proposal(r) for r in rows]

    def decisions(self, limit: int = 100, now: datetime | None = None) -> list[dict]:
        """The decision log, newest first."""
        with self._tx(now or utcnow()) as con:
            rows = con.execute("SELECT * FROM decisions ORDER BY seq DESC LIMIT ?", (limit,))
            return [dict(r) for r in rows]


def _proposal(row: sqlite3.Row) -> dict:
    p = dict(row)
    p["details"] = json.loads(p["details"])
    decision_keys = ("actor", "decided_at", "reason", "token_id")
    decision = {k: p.pop(k) for k in decision_keys}
    p["decision"] = None if p["state"] == "pending" else decision
    return p
