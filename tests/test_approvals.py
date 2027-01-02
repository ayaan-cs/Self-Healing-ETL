import base64
import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from anomaly_detector.anomaly.detect import record_alerts
from anomaly_detector.approvals import tokens
from anomaly_detector.approvals.api import create_app
from anomaly_detector.approvals.ingest import ingest
from anomaly_detector.approvals.queue import (
    ApprovalQueue,
    NewProposal,
    NotPending,
    TokenAlreadyUsed,
)
from anomaly_detector.cli import main
from anomaly_detector.snapshots.drift import DriftEvent
from anomaly_detector.snapshots.store import SnapshotStore

SECRET = b"s" * 48
T0 = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
FORBIDDEN = ("retrain", "promote", "rollback", "suppress", "schema", "execute", "run", "apply")


class Clock:
    def __init__(self, t: datetime = T0):
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def proposal(ref: str, subject: str | None = None, source: str = "drift") -> NewProposal:
    return NewProposal(source, ref, subject or f"s:{ref}", "t1", "confirm", f"p {ref}", {"r": ref})


@pytest.fixture
def queue(tmp_path):
    return ApprovalQueue(tmp_path / "q.db")


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def client(queue, clock):
    return TestClient(create_app(queue, SECRET, clock))


def token(pid: str, action: str = "approve", actor: str = "alice", **kw) -> str:
    return tokens.issue(SECRET, pid, action, actor, kw.pop("now", T0), **kw)


def decide(client, pid, action="approve", tok=None, reason="looks right"):
    tok = tok or token(pid, action)
    return client.post(f"/proposals/{pid}/{action}", json={"token": tok, "reason": reason})


@pytest.fixture
def store(tmp_path):
    """A live snapshot store holding two open drift proposals and two recorded alerts."""
    store = SnapshotStore(tmp_path / "store")
    events = [
        DriftEvent("orders", "added", "coupon", new_name="coupon", new_type="VARCHAR"),
        DriftEvent("orders", "retyped", "amount", old_type="INTEGER", new_type="DOUBLE"),
    ]
    store.record_proposals("orders", events, date(2026, 12, 30), "run-1", "abc123")
    alerts = pd.DataFrame(
        {
            "detector": ["stl", "iforest"],
            "table": ["orders", "users"],
            "day": [date(2026, 12, 30), date(2026, 12, 30)],
            "family": ["rows", "multivariate"],
            "metric": ["rows", ""],
            "column": ["", ""],
            "score": [6.2, 0.71],
            "threshold": [4.0, 0.67],
            "status": ["proposed", "proposed"],
        }
    )
    record_alerts(store, alerts, "detect-1")
    return store


def counts(new: dict[str, list[str]]) -> dict[str, int]:
    return {k: len(v) for k, v in new.items()}


def tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def table_counts(queue: ApprovalQueue) -> dict[str, int]:
    con = sqlite3.connect(queue.path)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {n: con.execute(f"SELECT count(*) FROM {n}").fetchone()[0] for n in names}
    finally:
        con.close()


# --- queue ---------------------------------------------------------------------------------


def test_queue_uses_wal_and_is_append_only(queue):
    pid = queue.add(proposal("a"), T0)
    queue.decide(pid, "approved", "alice", "ok", "tok-1", T0)
    con = sqlite3.connect(queue.path)
    try:
        assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for sql in (
            "UPDATE decisions SET state = 'rejected'",
            "DELETE FROM decisions",
            "UPDATE proposals SET summary = 'x'",
            "DELETE FROM proposals",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                con.execute(sql)
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            con.execute(
                "INSERT INTO decisions (proposal_id, state, actor, decided_at, reason) "
                "VALUES (?, 'rejected', 'bob', 'now', 'second decision')",
                (pid,),
            )
    finally:
        con.close()
    assert queue.get(pid, T0)["state"] == "approved"


def test_adding_is_idempotent_and_newer_proposal_supersedes_pending_one(queue):
    first = queue.add(proposal("a", subject="orders.amount"), T0)
    assert queue.add(proposal("a", subject="orders.amount"), T0) is None
    second = queue.add(proposal("b", subject="orders.amount"), T0 + timedelta(hours=1))
    old = queue.get(first, T0 + timedelta(hours=1))
    assert old["state"] == "superseded"
    assert old["decision"]["actor"] == "system"
    assert old["decision"]["reason"] == f"superseded by {second}"
    assert queue.get(second, T0 + timedelta(hours=1))["state"] == "pending"
    with pytest.raises(NotPending, match="superseded"):
        queue.decide(first, "approved", "alice", "ok", "tok-1", T0 + timedelta(hours=1))


def test_decided_proposal_is_not_superseded(queue):
    first = queue.add(proposal("a", subject="x"), T0)
    queue.decide(first, "rejected", "alice", "false alarm", "tok-1", T0)
    queue.add(proposal("b", subject="x"), T0)
    assert queue.get(first, T0)["state"] == "rejected"


def test_pending_proposals_expire_after_seven_days_by_default(queue):
    pid = queue.add(proposal("a"), T0)
    assert queue.get(pid, T0 + timedelta(days=7) - timedelta(seconds=1))["state"] == "pending"
    expired = queue.get(pid, T0 + timedelta(days=7))
    assert expired["state"] == "expired"
    assert expired["decision"]["actor"] == "system"
    assert expired["decision"]["decided_at"] == expired["expires_at"]
    with pytest.raises(NotPending, match="expired"):
        queue.decide(pid, "approved", "alice", "late", "tok-1", T0 + timedelta(days=8))


def test_expiry_is_configurable(tmp_path):
    queue = ApprovalQueue(tmp_path / "q.db", expire_after=timedelta(days=2))
    pid = queue.add(proposal("a"), T0)
    assert queue.get(pid, T0 + timedelta(days=2))["state"] == "expired"
    with pytest.raises(ValueError, match="positive"):
        ApprovalQueue(tmp_path / "q2.db", expire_after=timedelta(0))


def test_concurrent_use_of_one_token_records_exactly_one_decision(tmp_path):
    queue = ApprovalQueue(tmp_path / "q.db")
    pid = queue.add(proposal("a"), T0)
    results = []

    def attempt():
        try:
            queue.decide(pid, "approved", "alice", "ok", "tok-1", T0)
            results.append("ok")
        except (TokenAlreadyUsed, NotPending):
            results.append("refused")

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["ok"] + ["refused"] * 7
    assert len(queue.decisions(now=T0)) == 1


# --- tokens --------------------------------------------------------------------------------


def test_secret_comes_from_the_environment_and_must_be_long():
    assert tokens.load_secret({tokens.SECRET_ENV: "x" * 32}) == b"x" * 32
    for env in ({}, {tokens.SECRET_ENV: "short"}):
        with pytest.raises(RuntimeError, match=tokens.SECRET_ENV):
            tokens.load_secret(env)


def test_token_round_trip_and_expiry():
    tok = token("p1", ttl=timedelta(hours=1))
    claims = tokens.verify(SECRET, tok, T0 + timedelta(minutes=59))
    assert (claims.pid, claims.act, claims.sub) == ("p1", "approve", "alice")
    with pytest.raises(tokens.InvalidToken, match="expired"):
        tokens.verify(SECRET, tok, T0 + timedelta(hours=1))


def _reencode(tok: str, **changes) -> str:
    version, payload, sig = tok.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    forged = base64.urlsafe_b64encode(json.dumps({**claims, **changes}).encode()).rstrip(b"=")
    return f"{version}.{forged.decode()}.{sig}"


@pytest.mark.parametrize(
    "tamper",
    [
        lambda t: _reencode(t, pid="p2"),
        lambda t: _reencode(t, act="reject"),
        lambda t: _reencode(t, sub="mallory"),
        lambda t: _reencode(t, exp=2**40),
        lambda t: t[:-2] + ("AA" if not t.endswith("AA") else "BB"),
        lambda t: tokens.issue(b"w" * 48, "p1", "approve", "alice", T0),
        lambda t: "v2" + t[2:],
        lambda t: t.rsplit(".", 1)[0],
        lambda t: "garbage",
    ],
)
def test_tampered_or_foreign_tokens_are_rejected(tamper):
    with pytest.raises(tokens.InvalidToken):
        tokens.verify(SECRET, tamper(token("p1")), T0)


def test_issue_requires_a_person_and_a_known_action():
    with pytest.raises(ValueError, match="person"):
        tokens.issue(SECRET, "p1", "approve", "  ", T0)
    with pytest.raises(ValueError, match="action"):
        tokens.issue(SECRET, "p1", "promote", "alice", T0)


# --- API -----------------------------------------------------------------------------------


def test_every_approval_and_rejection_is_logged_with_who_when_why(client, queue, clock):
    pids = [queue.add(proposal(r), T0) for r in "abcde"]
    for i, pid in enumerate(pids):
        clock.t = T0 + timedelta(minutes=i)
        action = "approve" if i % 2 == 0 else "reject"
        tok = token(pid, action, actor=f"user{i}")
        r = decide(client, pid, action, tok, reason=f"reason {i}")
        assert r.status_code == 200, r.text
        assert r.json()["executed"] is False
    log = client.get("/decisions").json()
    assert len(log) == 5
    for i, entry in enumerate(reversed(log)):
        assert entry["proposal_id"] == pids[i]
        assert entry["state"] == ("approved" if i % 2 == 0 else "rejected")
        assert entry["actor"] == f"user{i}"
        assert entry["reason"] == f"reason {i}"
        assert entry["decided_at"] == (T0 + timedelta(minutes=i)).isoformat(timespec="microseconds")
        assert entry["token_id"]
    assert [p["state"] for p in client.get("/proposals").json()] == [
        "approved",
        "rejected",
        "approved",
        "rejected",
        "approved",
    ]


def test_replayed_token_is_rejected(client, queue):
    pid = queue.add(proposal("a"), T0)
    tok = token(pid)
    assert decide(client, pid, tok=tok).status_code == 200
    again = decide(client, pid, tok=tok)
    assert again.status_code == 409
    assert again.json()["detail"] == "token already used"
    assert len(queue.decisions(now=T0)) == 1


def test_expired_token_is_rejected(client, queue, clock):
    pid = queue.add(proposal("a"), T0)
    tok = token(pid, ttl=timedelta(hours=1))
    clock.t = T0 + timedelta(hours=1)
    r = decide(client, pid, tok=tok)
    assert r.status_code == 401
    assert "expired" in r.json()["detail"]
    assert queue.get(pid, clock.t)["state"] == "pending"


def test_tampered_token_is_rejected_and_records_nothing(client, queue):
    a, b = queue.add(proposal("a"), T0), queue.add(proposal("b"), T0)
    for tok in (_reencode(token(a), pid=b), _reencode(token(b), sub="mallory")):
        r = decide(client, b, tok=tok)
        assert r.status_code == 401
        assert "bad signature" in r.json()["detail"]
    assert queue.decisions(now=T0) == []


def test_token_only_works_for_its_own_proposal_and_action(client, queue):
    a, b = queue.add(proposal("a"), T0), queue.add(proposal("b"), T0)
    assert decide(client, b, tok=token(a)).status_code == 401
    assert decide(client, a, "approve", tok=token(a, "reject")).status_code == 401
    assert queue.decisions(now=T0) == []


def test_decisions_on_expired_superseded_or_unknown_proposals_are_refused(client, queue, clock):
    old = queue.add(proposal("a", subject="x"), T0)
    queue.add(proposal("b", subject="x"), T0)
    assert decide(client, old).status_code == 409
    stale = queue.add(proposal("c"), T0)
    clock.t = T0 + timedelta(days=7, seconds=1)
    r = decide(client, stale, tok=token(stale, now=clock.t))
    assert r.status_code == 409
    assert "expired" in r.json()["detail"]
    assert decide(client, "nope", tok=token("nope", now=clock.t)).status_code == 404


def test_reason_is_required_and_actor_cannot_be_set_by_the_caller(client, queue):
    pid = queue.add(proposal("a"), T0)
    for body in (
        {"token": token(pid), "reason": "   "},
        {"token": token(pid)},
        {"token": token(pid), "reason": "ok", "actor": "mallory"},
    ):
        assert client.post(f"/proposals/{pid}/approve", json=body).status_code == 422
    assert queue.decisions(now=T0) == []


def test_read_endpoints(client, queue):
    pid = queue.add(proposal("a"), T0)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get(f"/proposals/{pid}").json()["details"] == {"r": "a"}
    assert client.get("/proposals/nope").status_code == 404
    assert [p["proposal_id"] for p in client.get("/proposals?state=pending").json()] == [pid]
    assert client.get("/proposals?state=approved").json() == []
    assert client.get("/proposals?state=bogus").status_code == 422


# --- nothing acts automatically ------------------------------------------------------------


def test_api_exposes_only_read_and_decision_routes(client):
    routes = {(m, r.path) for r in client.app.routes for m in getattr(r, "methods", ())}
    writes = {(m, p) for m, p in routes if m not in ("GET", "HEAD")}
    assert writes == {
        ("POST", "/proposals/{proposal_id}/approve"),
        ("POST", "/proposals/{proposal_id}/reject"),
    }
    for _, path in routes:
        assert not any(word in path.lower() for word in FORBIDDEN), path


def test_api_module_loads_no_detector_store_or_orchestration_code():
    code = "import sys, anomaly_detector.approvals.api;print('\\n'.join(sorted(sys.modules)))"
    loaded = set(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                check=True).stdout.split())  # fmt: skip
    for prefix in (
        "anomaly_detector.snapshots",
        "anomaly_detector.anomaly",
        "anomaly_detector.generator",
        "sklearn",
        "statsmodels",
        "prophet",
        "prefect",
        "mlflow",
        "duckdb",
        "psycopg",
    ):
        assert not any(m == prefix or m.startswith(prefix + ".") for m in loaded), prefix


def test_decisions_change_nothing_but_the_decision_log(tmp_path, store, monkeypatch, clock):
    queue = ApprovalQueue(tmp_path / "q.db")
    assert counts(ingest(queue, store.root, T0)) == {"drift": 2, "anomaly": 2}
    before_store, before_tables = tree_digest(store.root), table_counts(queue)

    def forbidden(*args, **kwargs):
        raise AssertionError("an approval endpoint tried to act")

    import anomaly_detector.anomaly.detect as detect
    import anomaly_detector.snapshots.daily as daily

    for obj, name in [
        (SnapshotStore, "approve"),
        (SnapshotStore, "append"),
        (SnapshotStore, "resolve"),
        (SnapshotStore, "record_proposals"),
        (SnapshotStore, "mark_replay"),
        (daily, "approve_schema"),
        (daily, "run_daily"),
        (detect, "record_alerts"),
        (detect, "score_store"),
        (subprocess, "Popen"),
    ]:
        monkeypatch.setattr(obj, name, forbidden)

    client = TestClient(create_app(queue, SECRET, clock))
    pending = client.get("/proposals?state=pending").json()
    assert {p["action"] for p in pending} == {"accept_schema_change", "confirm_anomaly"}
    for i, p in enumerate(pending):
        action = "approve" if i % 2 == 0 else "reject"
        r = decide(client, p["proposal_id"], action, reason="reviewed")
        assert r.status_code == 200
        assert r.json()["executed"] is False

    assert tree_digest(store.root) == before_store
    after = table_counts(queue)
    assert after.pop("decisions") == before_tables.pop("decisions") + len(pending)
    assert after == before_tables
    assert len(SnapshotStore(store.root).open_proposals()) == 2


# --- ingest and CLI ------------------------------------------------------------------------


def test_ingest_records_drift_and_alerts_once_and_reads_the_store_only(tmp_path, store):
    queue = ApprovalQueue(tmp_path / "q.db")
    before = tree_digest(store.root)
    assert counts(ingest(queue, store.root, T0)) == {"drift": 2, "anomaly": 2}
    assert counts(ingest(queue, store.root, T0)) == {"drift": 0, "anomaly": 0}
    assert tree_digest(store.root) == before
    by_source = {}
    for p in queue.list_proposals(now=T0):
        by_source.setdefault(p["source"], []).append(p)
    assert {p["details"]["kind"] for p in by_source["drift"]} == {"added", "retyped"}
    iforest = next(p for p in by_source["anomaly"] if p["details"]["detector"] == "iforest")
    assert iforest["summary"].startswith("iforest alert on users multivariate for 2026-12-30")
    assert iforest["details"]["score"] == pytest.approx(0.71)


def test_ingest_refuses_a_replay_store_unless_asked(tmp_path):
    store = SnapshotStore(tmp_path / "replay")
    store.mark_replay()
    queue = ApprovalQueue(tmp_path / "q.db")
    with pytest.raises(ValueError, match="replay store"):
        ingest(queue, store.root)
    assert counts(ingest(queue, store.root, allow_replay=True)) == {"drift": 0, "anomaly": 0}


def test_cli_token_then_api_decision(tmp_path, store, monkeypatch, capsys):
    db = tmp_path / "q.db"
    monkeypatch.setenv(tokens.SECRET_ENV, SECRET.decode())
    main(["queue-ingest", "--db", str(db), "--store", str(store.root)])
    assert "Recorded 2 drift and 2 anomaly proposals" in capsys.readouterr().out
    queue = ApprovalQueue(db)
    pid = queue.list_proposals("pending")[0]["proposal_id"]
    main(["queue-token", "--db", str(db), "--proposal", pid, "--action", "reject", "--to", "bob"])
    tok = capsys.readouterr().out.strip()
    client = TestClient(create_app(queue, SECRET))
    r = client.post(f"/proposals/{pid}/reject", json={"token": tok, "reason": "false alarm"})
    assert r.status_code == 200
    assert r.json()["decision"]["actor"] == "bob"
    with pytest.raises(SystemExit, match="rejected, not pending"):
        main(["queue-token", "--db", str(db), "--proposal", pid, "--action", "approve",
              "--to", "bob"])  # fmt: skip


def test_serve_binds_loopback_by_default_and_needs_the_secret(tmp_path, monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    db = ["--db", str(tmp_path / "q.db")]
    monkeypatch.delenv(tokens.SECRET_ENV, raising=False)
    with pytest.raises(RuntimeError, match=tokens.SECRET_ENV):
        main(["serve", *db])
    monkeypatch.setenv(tokens.SECRET_ENV, SECRET.decode())
    main(["serve", *db])
    assert calls[-1] == {"host": "127.0.0.1", "port": 8000}
    for host in ("0.0.0.0", "192.168.1.5", "example.com"):
        with pytest.raises(SystemExit, match="--allow-remote"):
            main(["serve", *db, "--host", host])
    main(["serve", *db, "--host", "0.0.0.0", "--allow-remote"])
    assert calls[-1]["host"] == "0.0.0.0"
    assert len(calls) == 2
