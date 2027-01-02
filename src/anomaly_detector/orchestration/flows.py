"""Prefect flows. Detection flows record proposals and exit; only the apply flow acts.

- detect_flow: snapshot a source (optional), score the store with the champion thresholds,
  record alerts, put new proposals in the approval queue, notify Slack (dry-run by default),
  and exit. It never waits for, or acts on, a decision.
- compare_flow: score a candidate threshold set against the champion on labeled synthetic
  warehouses, register the candidate with its metrics, and propose promoting it if it is
  better. It never moves an alias.
- apply_flow: run the action of each decision a person approved with a signed token, exactly
  once, logging claimed/succeeded/failed in the queue. Failures are not retried automatically.
"""

from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, serve, task
from prefect.deployments.runner import EntrypointType

from ..anomaly.detect import alerts_from, record_alerts, score_store
from ..anomaly.evaluate import Label, report, windowed_labels
from ..anomaly.stl import StlConfig
from ..anomaly.thresholds import Thresholds
from ..approvals import tokens
from ..approvals.ingest import ingest
from ..approvals.queue import AlreadyClaimed, ApprovalQueue, NewProposal
from ..generator.warehouse import load_labels
from ..snapshots.store import SnapshotStore
from .actions import HANDLERS, ActionContext
from .notify import PER_MESSAGE, SlackNotifier, digest_messages, review_links
from .registry import CHAMPION, MODEL, Registry, champion_thresholds

DEFAULT_BUDGET = 5.0  # false alerts per week across a 50-table warehouse (Phase 3)


@task
def snapshot_task(store: str, day: date, run_id: str, duckdb: str | None, postgres: str | None,
                  source_schema: str | None) -> int:  # fmt: skip
    from ..snapshots.daily import run_daily
    from ..snapshots.sources import DuckDBSource, PostgresSource

    if duckdb:
        import duckdb as duckdb_lib

        with duckdb_lib.connect(duckdb, read_only=True) as con:
            results = run_daily(
                DuckDBSource(con, source_schema or "main"), SnapshotStore(store), day, run_id
            )
    else:
        import psycopg

        with psycopg.connect(postgres, autocommit=True) as conn:
            source = PostgresSource(conn, source_schema or "public")
            results = run_daily(source, SnapshotStore(store), day, run_id)
    return len(results)


@task
def detect_task(store: str, thresholds: dict, country: str, run_id: str) -> int:
    if not SnapshotStore(store).tables():
        return 0
    alerts = alerts_from(score_store(Path(store), StlConfig(), country), Thresholds(**thresholds))
    record_alerts(SnapshotStore(store), alerts, run_id)
    return len(alerts)


@task
def ingest_task(db: str, store: str, expire_days: float, allow_replay: bool) -> list[str]:
    queue = ApprovalQueue(Path(db), timedelta(days=expire_days))
    new = ingest(queue, Path(store), allow_replay=allow_replay)
    return new["drift"] + new["anomaly"]


@task
def notify_task(db: str, send: bool, outbox: str, base_url: str, reviewer: str | None,
                link_ttl_hours: float) -> list[str]:  # fmt: skip
    """Send every pending proposal not yet notified, including any a failed earlier send left."""
    queue = ApprovalQueue(Path(db))
    now = datetime.now(UTC)
    pending = queue.unnotified(now)
    if not pending:
        return []
    links = {}
    if reviewer:
        secret, ttl = tokens.load_secret(), timedelta(hours=link_ttl_hours)
        links = {
            p["proposal_id"]: review_links(base_url, p["proposal_id"], secret, reviewer, now, ttl)
            for p in pending
        }
    notifier = SlackNotifier(Path(outbox), send=send)
    sent = []
    for i, message in enumerate(digest_messages(pending, links)):
        sent.append(notifier.send(message))
        chunk = pending[i * PER_MESSAGE : (i + 1) * PER_MESSAGE]
        queue.mark_notified([p["proposal_id"] for p in chunk], sent[-1], now)
    return sent


@flow(name="detect-and-propose")
def detect_flow(
    store: str,
    db: str,
    registry: str | None = None,
    duckdb: str | None = None,
    postgres: str | None = None,
    source_schema: str | None = None,
    day: date | None = None,
    run_id: str | None = None,
    country: str = "US",
    allow_replay: bool = False,
    send: bool = False,
    outbox: str = "data/slack-outbox.jsonl",
    base_url: str = "http://127.0.0.1:8000",
    reviewer: str | None = None,
    link_ttl_hours: float = 24.0,
    expire_days: float = 7.0,
) -> dict:
    """Detect, record proposals, notify, exit. Nothing here acts on a proposal."""
    log = get_run_logger()
    now = datetime.now(UTC)
    run_id = run_id or now.strftime("flow-%Y%m%dT%H%M%SZ")
    snapshotted = 0
    if duckdb or postgres:
        day = day or now.date() - timedelta(days=1)
        snapshotted = snapshot_task(store, day, run_id, duckdb, postgres, source_schema)
    th, version = champion_thresholds(Registry(Path(registry)) if registry else None)
    alerts = detect_task(store, asdict(th), country, run_id)
    if send:
        SlackNotifier(Path(outbox), send=True)  # refuse a bad webhook before recording anything
    new = ingest_task(db, store, expire_days, allow_replay)
    sent = notify_task(db, send, outbox, base_url, reviewer, link_ttl_hours)
    summary = {
        "run_id": run_id,
        "tables_snapshotted": snapshotted,
        "thresholds_version": version,
        "alerts": alerts,
        "new_proposals": len(new),
        "slack": sent,
    }
    log.info("recorded proposals and exiting: %s", summary)
    return summary


def _labeled_scores(data: Path, names: list[str], scores_dir: Path | None):
    """Pooled scores and labels of generated warehouses <data>/<name> (store <name>-snap)."""
    frames, labels = [], []
    for name in names:
        cached = scores_dir / f"scores-{name}-holidays.parquet" if scores_dir else None
        if cached and cached.exists():
            s = pd.read_parquet(cached)
        else:
            s = score_store(data / f"{name}-snap", StlConfig())
        frames.append(s.assign(table=name + "/" + s["table"], seed=name))
        for a in windowed_labels(load_labels(data / name)):
            labels.append(Label(f"{name}/{a.anomaly_id}", f"{name}/{a.table}", a.type, a.start,
                                a.end, a.column))  # fmt: skip
    return pd.concat(frames, ignore_index=True), labels


def better(candidate: dict, champion: dict, budget: float) -> bool:
    """No lower recall, within the false-alert budget, and strictly better on one of the two."""
    rc, rh = candidate["recall_any"], champion["recall_any"]
    fc, fh = candidate["false_per_week"], champion["false_per_week"]
    return rc >= rh and fc <= budget and (rc > rh or fc < fh)


@flow(name="compare-and-propose-promotion")
def compare_flow(
    db: str,
    registry: str,
    data: str,
    seeds: list[str],
    candidate: dict[str, float],
    proposer: str,
    scores_dir: str | None = None,
    budget_false_per_week: float = DEFAULT_BUDGET,
    note: str = "",
) -> dict:
    """Register a candidate and, if it beats the champion, propose promoting it. Never promotes."""
    log = get_run_logger()
    reg = Registry(Path(registry))
    champ_th, champ_version = champion_thresholds(reg)
    cand_th = Thresholds(**candidate)
    scores, labels = _labeled_scores(Path(data), seeds, Path(scores_dir) if scores_dir else None)
    champ = report(scores, labels, champ_th)["overall"]
    cand = report(scores, labels, cand_th)["overall"]
    metrics = {
        "seeds": seeds,
        "overall": cand,
        "champion_version": champ_version,
        "champion_overall": champ,
        "budget_false_per_week": budget_false_per_week,
    }
    version = reg.register(asdict(cand_th), metrics, proposer, note)
    result = {
        "version": version,
        "candidate": cand,
        "champion": champ,
        "champion_version": champ_version,
        "proposal_id": None,
    }
    if better(cand, champ, budget_false_per_week):
        result["proposal_id"] = ApprovalQueue(Path(db)).add(
            NewProposal(
                source="model",
                source_ref=f"{MODEL}:v{version}:{CHAMPION}",
                subject=f"model:{MODEL}:{CHAMPION}",
                table="",
                action="promote_model",
                summary=(
                    f"promote {MODEL} v{version} to {CHAMPION}: recall {cand['recall_any']} vs "
                    f"{champ['recall_any']}, false/week {cand['false_per_week']} vs "
                    f"{champ['false_per_week']} (champion "
                    f"{'v' + str(champ_version) if champ_version else 'defaults'})"
                ),
                details={
                    "name": MODEL,
                    "alias": CHAMPION,
                    "version": version,
                    **metrics,
                    "config": asdict(cand_th),
                },  # fmt: skip
            )
        )
    log.info("compared and exiting: %s", result)
    return result


@task(retries=0)
def run_action(decision: dict, db: str, store: str | None, registry: str | None,
               runner: str) -> dict:  # fmt: skip
    queue = ApprovalQueue(Path(db))
    seq = decision["decision_seq"]
    try:
        queue.claim(seq, runner)
    except AlreadyClaimed:
        return {"decision_seq": seq, "outcome": "claimed elsewhere"}
    ctx = ActionContext(
        queue,
        Path(store) if store else None,
        Registry(Path(registry)) if registry else None,
        datetime.now(UTC),
    )
    handler = HANDLERS.get(decision["action"])
    try:
        if handler is None:
            raise ValueError(f"no handler for action {decision['action']!r}")
        detail = handler(decision, ctx)
    except Exception as e:
        queue.finish(seq, False, runner, f"{type(e).__name__}: {e}")
        return {"decision_seq": seq, "outcome": "failed", "detail": str(e)}
    queue.finish(seq, True, runner, detail)
    return {"decision_seq": seq, "outcome": "succeeded", "detail": detail}


@flow(name="apply-approved-actions")
def apply_flow(
    db: str, store: str | None = None, registry: str | None = None, runner: str = "apply-flow"
) -> list[dict]:
    """Run the action of every decision a person approved with a signed token, once each."""
    log = get_run_logger()
    results = [
        run_action(d, db, store, registry, runner)
        for d in ApprovalQueue(Path(db)).approved_actions()
    ]
    log.info("applied %d approved decision(s): %s", len(results), results)
    return results


def serve_flows(
    detect_params: dict,
    apply_params: dict,
    detect_cron: str | None,
    apply_interval: timedelta | None,
) -> None:
    """Serve both flows from this process; apply has no schedule unless `apply_interval` is set."""
    serve(
        detect_flow.to_deployment(
            name="detect",
            cron=detect_cron,
            parameters=detect_params,
            entrypoint_type=EntrypointType.MODULE_PATH,
        ),
        apply_flow.to_deployment(
            name="apply",
            interval=apply_interval,
            parameters=apply_params,
            entrypoint_type=EntrypointType.MODULE_PATH,
        ),
    )
