import inspect
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from conftest import CFG
from fastapi.testclient import TestClient
from prefect.testing.utilities import prefect_test_harness

from anomaly_detector.anomaly.thresholds import Thresholds
from anomaly_detector.approvals import tokens
from anomaly_detector.approvals.api import create_app
from anomaly_detector.approvals.queue import ApprovalQueue, NewProposal, QueueError
from anomaly_detector.orchestration import actions, flows
from anomaly_detector.orchestration.notify import (
    PER_MESSAGE,
    RateLimiter,
    SlackNotifier,
    digest_messages,
    review_links,
)
from anomaly_detector.orchestration.registry import (
    CHAMPION,
    NotApproved,
    Registry,
    champion_thresholds,
)
from anomaly_detector.snapshots.replay import replay
from anomaly_detector.snapshots.store import SnapshotStore

SECRET = "k" * 48
T0 = datetime(2027, 1, 2, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module", autouse=True)
def prefect_backend():
    with prefect_test_harness(server_startup_timeout=120):
        yield


@pytest.fixture(scope="module")
def replayed(warehouse, tmp_path_factory):
    """<data>/w is a generated warehouse and <data>/w-snap its replayed snapshot store."""
    data = tmp_path_factory.mktemp("data")
    (data / "w").symlink_to(warehouse)
    replay(warehouse, SnapshotStore(data / "w-snap"), CFG.start_date, CFG.end_date)
    return data


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv(tokens.SECRET_ENV, SECRET)
    return SECRET.encode()


@pytest.fixture
def no_side_effects(monkeypatch):
    """Fail the test if anything posts to Slack, runs an action or moves an alias."""

    def forbidden(*args, **kwargs):
        raise AssertionError("a detection flow tried to act")

    monkeypatch.setattr(httpx.Client, "post", forbidden)
    monkeypatch.setattr(Registry, "set_alias", forbidden)
    monkeypatch.setattr(actions, "approve_schema", forbidden)
    for name in actions.HANDLERS:
        monkeypatch.setitem(actions.HANDLERS, name, forbidden)


def proposal(ref, action="confirm_anomaly", subject=None, source="anomaly", details=None):
    return NewProposal(source, ref, subject or f"s:{ref}", "t", action, f"p {ref}", details or {})


def human_decision(queue, pid, state="approved", actor="alice", now=None):
    tok = tokens.issue(SECRET.encode(), pid, "approve", actor, now or datetime.now(UTC))
    claims = tokens.verify(SECRET.encode(), tok, now or datetime.now(UTC))
    return queue.decide(pid, state, actor, "reviewed", claims.tid, now)


# --- detect flow: records proposals and exits -------------------------------------------------


def test_detect_flow_records_proposals_notifies_in_dry_run_and_acts_on_nothing(
    replayed, tmp_path, secret, no_side_effects
):
    db, reg, outbox = tmp_path / "q.db", tmp_path / "r.db", tmp_path / "outbox.jsonl"
    result = flows.detect_flow(
        store=str(replayed / "w-snap"), db=str(db), registry=str(reg), run_id="flow-t1",
        allow_replay=True, reviewer="alice", outbox=str(outbox),
    )  # fmt: skip
    queue = ApprovalQueue(db)
    proposals = queue.list_proposals(limit=1000)
    assert result["alerts"] > 0
    assert result["new_proposals"] == len(proposals) > 0
    assert result["thresholds_version"] is None
    assert {p["state"] for p in proposals} <= {"pending", "superseded"}
    assert all(d["actor"] == "system" for d in queue.decisions(limit=1000))
    assert queue.action_runs() == []
    assert Registry(reg).alias() is None

    pending = [p["proposal_id"] for p in proposals if p["state"] == "pending"]
    lines = [json.loads(line) for line in outbox.read_text().splitlines()]
    assert result["slack"] == ["dry-run"] * len(lines)
    assert len(lines) == -(-len(pending) // PER_MESSAGE)
    links = [
        part.split("|")[0]
        for line in lines
        for block in line["payload"]["blocks"][1:]
        for part in block["text"]["text"].split("<")[1:]
    ]
    assert len(links) == 2 * len(pending)
    for link in links:
        path, token = link.split("#")
        claims = tokens.verify(secret, token, datetime.now(UTC))
        assert path.endswith(f"/review/{claims.pid}")
        assert claims.pid in pending
        assert claims.sub == "alice"

    again = flows.detect_flow(
        store=str(replayed / "w-snap"), db=str(db), registry=str(reg), run_id="flow-t2",
        allow_replay=True, outbox=str(outbox),
    )  # fmt: skip
    assert again["new_proposals"] == 0
    assert again["slack"] == []
    assert queue.action_runs() == []


def test_flows_never_pause_for_or_wait_on_a_decision():
    source = inspect.getsource(flows)
    for waiting in ("pause_flow_run", "suspend_flow_run", "wait_for_input", "receive_input"):
        assert waiting not in source


def test_cli_flows_serve_schedules_detect_only(monkeypatch, tmp_path):
    from anomaly_detector.cli import main

    served = []
    monkeypatch.setattr(flows, "serve", lambda *deployments: served.extend(deployments))
    main(["flows-serve", "--db", str(tmp_path / "q.db"), "--reviewer", "alice"])
    detect, apply = served
    assert (detect.name, apply.name) == ("detect", "apply")
    assert len(detect.schedules) == 1
    assert apply.schedules == []
    assert detect.parameters["send"] is False
    assert detect.parameters["reviewer"] == "alice"


def test_failed_send_leaves_proposals_for_the_next_run_to_notify(
    replayed, tmp_path, secret, no_side_effects, monkeypatch
):
    db, outbox = tmp_path / "q.db", tmp_path / "outbox.jsonl"
    args = dict(store=str(replayed / "w-snap"), db=str(db), allow_replay=True, outbox=str(outbox))

    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    with pytest.raises(RuntimeError, match="SLACK_WEBHOOK_URL"):
        flows.detect_flow(**args, run_id="flow-refused", send=True)
    assert not db.exists() or ApprovalQueue(db).list_proposals(limit=1000) == []

    working = SlackNotifier.send

    def broken(self, payload):
        raise RuntimeError("webhook unreachable")

    monkeypatch.setattr(SlackNotifier, "send", broken)
    with pytest.raises(RuntimeError, match="webhook unreachable"):
        flows.detect_flow(**args, run_id="flow-broken")
    queue = ApprovalQueue(db)
    pending = [p for p in queue.list_proposals(limit=1000) if p["state"] == "pending"]
    assert pending
    assert queue.unnotified() == pending

    monkeypatch.setattr(SlackNotifier, "send", working)
    again = flows.detect_flow(**args, run_id="flow-retry")
    assert again["new_proposals"] == 0
    assert again["slack"] == ["dry-run"] * -(-len(pending) // PER_MESSAGE)
    assert queue.unnotified() == []
    assert flows.detect_flow(**args, run_id="flow-after")["slack"] == []


def test_served_deployment_entrypoints_load_as_modules(monkeypatch):
    """Prefect runs a scheduled deployment by loading its entrypoint; relative imports must work."""
    from prefect.flows import load_flow_from_entrypoint

    served = []
    monkeypatch.setattr(flows, "serve", lambda *deployments: served.extend(deployments))
    flows.serve_flows({"db": "q.db"}, {"db": "q.db"}, "0 7 * * *", None)
    assert [d.entrypoint for d in served] == [
        "anomaly_detector.orchestration.flows.detect_flow",
        "anomaly_detector.orchestration.flows.apply_flow",
    ]
    for deployment, flow in zip(served, (flows.detect_flow, flows.apply_flow), strict=True):
        assert load_flow_from_entrypoint(deployment.entrypoint).name == flow.name


def test_apply_deployment_has_no_schedule_by_default():
    apply = flows.apply_flow.to_deployment(name="apply", interval=None)
    detect = flows.detect_flow.to_deployment(name="detect", cron="0 7 * * *")
    assert apply.schedules == []
    assert len(detect.schedules) == 1


# --- apply flow: only logged human approvals, exactly once -------------------------------------


def test_apply_flow_runs_only_token_approved_human_decisions_once(tmp_path, secret, monkeypatch):
    queue = ApprovalQueue(tmp_path / "q.db")
    now = datetime.now(UTC)
    ran = []

    def handler(decision, ctx):
        ran.append(decision["proposal_id"])
        if decision["details"].get("fail"):
            raise RuntimeError("store unavailable")
        return "done"

    monkeypatch.setitem(actions.HANDLERS, "confirm_anomaly", handler)
    approved = queue.add(proposal("approved"), now)
    failing = queue.add(proposal("failing", details={"fail": True}), now)
    rejected = queue.add(proposal("rejected"), now)
    queue.add(proposal("pending"), now)
    queue.add(proposal("old", subject="x"), now)
    queue.add(proposal("new", subject="x"), now)  # supersedes "old"
    queue.add(proposal("stale"), now - timedelta(days=8))  # expired
    forged = queue.add(proposal("forged"), now)
    human_decision(queue, approved)
    human_decision(queue, failing)
    human_decision(queue, rejected, state="rejected")
    con = sqlite3.connect(queue.path)
    con.execute(
        "INSERT INTO decisions (proposal_id, state, actor, decided_at, reason) "
        "VALUES (?, 'approved', 'mallory', ?, 'no token')",
        (forged, now.isoformat()),
    )
    con.commit()
    con.close()

    results = flows.apply_flow(db=str(queue.path))
    assert sorted(ran) == sorted([approved, failing])
    assert {r["outcome"] for r in results} == {"succeeded", "failed"}
    runs = [(r["decision_seq"], r["event"]) for r in queue.action_runs()]
    assert sorted(e for _, e in runs) == ["claimed", "claimed", "failed", "succeeded"]

    assert flows.apply_flow(db=str(queue.path)) == []
    assert len(ran) == 2
    with pytest.raises(QueueError, match="not a person's approval"):
        queue.claim(999, "test")


def test_schema_and_anomaly_actions_use_the_deciders_name(tmp_path, secret, monkeypatch):
    store = SnapshotStore(tmp_path / "store")
    store.root.mkdir()
    calls = []
    monkeypatch.setattr(
        actions, "approve_schema", lambda *a: calls.append(a) or {"approved": ["x"]}
    )
    queue = ApprovalQueue(tmp_path / "q.db")
    drift = queue.add(
        proposal("d", "accept_schema_change", source="drift",
                 details={"table": "orders", "schema_id": "abc123"}),
    )  # fmt: skip
    alert = queue.add(proposal("a", details={"detector": "stl", "table": "orders"}))
    human_decision(queue, drift, actor="bob")
    human_decision(queue, alert, actor="carol")
    results = flows.apply_flow(db=str(queue.path), store=str(store.root))
    assert [r["outcome"] for r in results] == ["succeeded", "succeeded"]
    (_, table, sid, by, _), = calls  # fmt: skip
    assert (table, sid) == ("orders", "abc123")
    assert by.startswith("bob (decision ")
    confirmed = json.loads((store.root / "anomaly" / "confirmed.jsonl").read_text())
    assert confirmed["confirmed_by"] == "carol"
    assert confirmed["alert"]["detector"] == "stl"


def test_actions_refuse_a_replay_store(tmp_path, secret):
    store = SnapshotStore(tmp_path / "replay")
    store.mark_replay()
    queue = ApprovalQueue(tmp_path / "q.db")
    human_decision(queue, queue.add(proposal("a")))
    (result,) = flows.apply_flow(db=str(queue.path), store=str(store.root))
    assert result["outcome"] == "failed"
    assert "replay store" in result["detail"]


# --- registry: manual-only alias promotion ----------------------------------------------------


def test_alias_moves_only_with_a_matching_human_approval(tmp_path, secret):
    queue, reg = ApprovalQueue(tmp_path / "q.db"), Registry(tmp_path / "r.db")
    v1 = reg.register({"rows": 4.0, "nulls": 4.5, "quantiles": 4.5, "iforest": 0.67}, {}, "ci")
    assert champion_thresholds(reg) == (Thresholds(), None)
    details = {"name": "anomaly-thresholds", "alias": CHAMPION, "version": v1}
    promote = queue.add(proposal("p", "promote_model", source="model", details=details))
    other = queue.add(proposal("o", details=details))
    rejected = queue.add(proposal("r", "promote_model", "r", "model", details))
    other_seq = human_decision(queue, other)["seq"]
    rejected_seq = human_decision(queue, rejected, state="rejected")["seq"]
    for seq in (999, other_seq, rejected_seq):
        with pytest.raises(NotApproved):
            reg.set_alias(queue, seq)
    seq = human_decision(queue, promote, actor="dana")["seq"]
    assert reg.set_alias(queue, seq)["set_by"] == "dana"
    assert reg.alias()["version"] == v1
    assert reg.alias()["alias"]["reason"] == "reviewed"
    with pytest.raises(NotApproved, match="already applied"):
        reg.set_alias(queue, seq)
    con = sqlite3.connect(reg.path)
    for sql in ("UPDATE alias_log SET version = 2", "DELETE FROM model_versions"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute(sql)
    con.close()


def test_compare_proposes_then_human_approval_promotes_and_detect_uses_champion(
    replayed, tmp_path, secret, monkeypatch
):
    db, reg_path = tmp_path / "q.db", tmp_path / "r.db"
    candidate = {"rows": 4.5, "nulls": 5.0, "quantiles": 5.0, "iforest": 0.7}
    common = dict(db=str(db), registry=str(reg_path), data=str(replayed), seeds=["w"],
                  proposer="ci")  # fmt: skip
    first = flows.compare_flow(candidate={**vars(Thresholds())}, **common)
    assert first["proposal_id"] is None  # identical to the champion: not strictly better
    monkeypatch.setattr(flows, "better", lambda *a: True)
    second = flows.compare_flow(candidate=candidate, **common)
    reg, queue = Registry(reg_path), ApprovalQueue(db)
    assert second["version"] == 2
    assert reg.alias() is None  # proposing never promotes
    pid = second["proposal_id"]
    assert queue.get(pid)["action"] == "promote_model"

    client = TestClient(create_app(queue, secret))
    tok = tokens.issue(secret, pid, "approve", "erin", datetime.now(UTC))
    r = client.post(f"/proposals/{pid}/approve", json={"token": tok, "reason": "fewer alerts"})
    assert r.status_code == 200
    assert r.json()["executed"] is False
    assert reg.alias() is None  # the API only recorded the decision

    (applied,) = flows.apply_flow(db=str(db), registry=str(reg_path))
    assert applied["outcome"] == "succeeded"
    champion = reg.alias()
    assert champion["version"] == 2
    assert champion["alias"]["set_by"] == "erin"
    assert champion_thresholds(reg) == (Thresholds(**candidate), 2)

    result = flows.detect_flow(
        store=str(replayed / "w-snap"), db=str(tmp_path / "q2.db"), registry=str(reg_path),
        run_id="flow-champ", allow_replay=True, outbox=str(tmp_path / "o.jsonl"),
    )  # fmt: skip
    assert result["thresholds_version"] == 2


def test_better_requires_no_recall_loss_within_budget():
    champ = {"recall_any": 0.9, "false_per_week": 4.0}
    assert flows.better({"recall_any": 0.9, "false_per_week": 3.0}, champ, 5.0)
    assert flows.better({"recall_any": 0.95, "false_per_week": 4.5}, champ, 5.0)
    assert not flows.better({"recall_any": 0.89, "false_per_week": 1.0}, champ, 5.0)
    assert not flows.better({"recall_any": 0.99, "false_per_week": 5.5}, champ, 5.0)
    assert not flows.better(champ, champ, 5.0)


# --- Slack ------------------------------------------------------------------------------------


def pending_proposals(n):
    return [
        {"proposal_id": f"{i:016x}", "source": "anomaly", "summary": f"alert {i}",
         "expires_at": "2027-01-09T12:00:00+00:00"}
        for i in range(n)
    ]  # fmt: skip


def test_dry_run_is_the_default_and_makes_no_request(tmp_path, monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    calls = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: calls.append(r)))
    notifier = SlackNotifier(tmp_path / "out.jsonl", client=client)
    assert notifier.send({"text": "hi"}) == "dry-run"
    assert calls == []
    assert json.loads((tmp_path / "out.jsonl").read_text()) == {
        "dry_run": True,
        "payload": {"text": "hi"},
    }
    with pytest.raises(RuntimeError, match="SLACK_WEBHOOK_URL"):
        SlackNotifier(tmp_path / "out.jsonl", send=True)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "http://hooks.example/insecure")
    with pytest.raises(RuntimeError, match="https"):
        SlackNotifier(tmp_path / "out.jsonl", send=True)


class FakeTime:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def test_sending_is_rate_limited_to_one_per_second_and_honours_retry_after(tmp_path):
    t = FakeTime()
    sent_at, replies = [], iter([200, 429, 200, 200])

    def handler(request):
        sent_at.append(t.now)
        t.now += 0.05
        code = next(replies)
        return httpx.Response(code, headers={"Retry-After": "2"} if code == 429 else {})

    notifier = SlackNotifier(
        tmp_path / "out.jsonl",
        send=True,
        webhook_url="https://hooks.slack.com/services/X",
        limiter=RateLimiter(1.0, t.clock, t.sleep),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert [notifier.send({"text": str(i)}) for i in range(3)] == ["sent"] * 3
    assert len(sent_at) == 4
    assert all(b - a >= 1.0 for a, b in zip(sent_at, sent_at[1:], strict=False))
    assert 2.0 in t.sleeps
    assert not (tmp_path / "out.jsonl").exists()


def test_persistent_429_gives_up(tmp_path):
    t = FakeTime()
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    notifier = SlackNotifier(
        tmp_path / "o", send=True, webhook_url="https://hooks.slack.com/services/X",
        limiter=RateLimiter(1.0, t.clock, t.sleep), client=client,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="429"):
        notifier.send({"text": "x"})


def test_digest_chunks_and_signed_links():
    props = pending_proposals(23)
    links = {
        p["proposal_id"]: review_links(
            "http://127.0.0.1:8000/", p["proposal_id"], SECRET.encode(), "alice", T0,
            timedelta(hours=1),
        )
        for p in props[:5]
    }  # fmt: skip
    messages = digest_messages(props, links)
    assert [len(m["blocks"]) - 1 for m in messages] == [10, 10, 3]
    first = messages[0]["blocks"][1]["text"]["text"]
    assert "<http://127.0.0.1:8000/review/0000000000000000#v1." in first
    assert "Review it in the approval queue" in messages[0]["blocks"][6]["text"]["text"]
    token = links[props[0]["proposal_id"]]["reject"].split("#")[1]
    claims = tokens.verify(SECRET.encode(), token, T0)
    assert (claims.act, claims.sub) == ("reject", "alice")


def test_review_page_records_nothing_and_carries_no_token(tmp_path):
    queue = ApprovalQueue(tmp_path / "q.db")
    pid = queue.add(proposal("a"))
    client = TestClient(create_app(queue, SECRET.encode()))
    page = client.get(f"/review/{pid}")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "location.hash" in page.text
    assert "v1." not in page.text
    assert client.get("/review/not-a-proposal").status_code == 404
    assert client.get("/review/" + "0" * 16).status_code == 404
    assert queue.decisions() == []


def test_phase_4_queue_file_is_refused_with_a_clear_error(tmp_path):
    from anomaly_detector.approvals import queue as q

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(q.SCHEMA.replace("'drift', 'anomaly', 'model'", "'drift', 'anomaly'"))
    con.close()
    with pytest.raises(RuntimeError, match="Phase 4 queue"):
        ApprovalQueue(path)


def test_cli_flow_apply_prints_results(tmp_path, secret, capsys):
    from anomaly_detector.cli import main

    db = tmp_path / "q.db"
    ApprovalQueue(db)
    main(["flow-apply", "--db", str(db), "--store", str(tmp_path), "--registry",
          str(tmp_path / "r.db")])  # fmt: skip
    assert json.loads(capsys.readouterr().out) == []


def test_orchestration_is_not_imported_by_the_api():
    import subprocess
    import sys

    code = "import sys, anomaly_detector.approvals.api; print('\\n'.join(sys.modules))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True).stdout.split()  # fmt: skip
    assert not any(m.startswith(("anomaly_detector.orchestration", "prefect")) for m in loaded)
