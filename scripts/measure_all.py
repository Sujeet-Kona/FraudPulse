#!/usr/bin/env python3
"""Read-only FraudPulse measurement snapshot.

Run from repository root: python3 scripts/measure_all.py
No event production, container restarts, DB writes, Redis writes, or Kafka resets.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "artifacts" / "measurements"
PROM_URL = os.getenv("FRAUDPULSE_PROMETHEUS_URL", "http://127.0.0.1:9090")
METRICS_URL = os.getenv("FRAUDPULSE_METRICS_URL", "http://127.0.0.1:8001/metrics")
HEALTH_URL = os.getenv("RISKFORGE_HEALTH_URL", "http://127.0.0.1:8000/health")
GROUP = os.getenv("FRAUDPULSE_KAFKA_GROUP", "fraudpulse-riskforge-v1")
ARTIFACT = ROOT / "artifacts/serving/riskforge_serving_artifact.joblib"


def run(args: list[str], timeout: int = 20) -> dict[str, Any]:
    try:
        p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True,
                           timeout=timeout, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(),
                "stderr": p.stderr.strip()}
    except Exception as exc:
        return {"error": str(exc)}


def get(url: str, timeout: int = 5) -> dict[str, Any]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FraudPulse-Measurer/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            try:
                return {"status": response.status, "data": json.loads(body)}
            except json.JSONDecodeError:
                return {"status": response.status, "text": body}
    except Exception as exc:
        return {"error": str(exc)}


def parse_prometheus(text: str) -> dict[str, Any]:
    values: dict[str, float] = {}
    histogram_samples: dict[str, dict[tuple[tuple[str, str], ...], dict[str, Any]]] = {}

    sample_pattern = re.compile(
        r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+([-+0-9.eE]+)$'
    )
    label_pattern = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"])*)"')

    histogram_families = {
        "transaction_processing_seconds",
        "detector_riskforge_http_request_seconds",
        "detector_kafka_publish_seconds",
    }

    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue

        match = sample_pattern.match(line)
        if not match:
            continue

        name, raw_labels, raw_value = match.groups()

        try:
            value = float(raw_value)
        except ValueError:
            continue

        labels = dict(label_pattern.findall(raw_labels or ""))

        suffix = next(
            (
                candidate
                for candidate in ("_bucket", "_sum", "_count")
                if name.endswith(candidate)
                and name[:-len(candidate)] in histogram_families
            ),
            None,
        )

        if suffix:
            family = name[:-len(suffix)]
            series_labels = tuple(sorted(
                (key, val) for key, val in labels.items() if key != "le"
            ))
            series = histogram_samples.setdefault(family, {}).setdefault(
                series_labels, {"buckets": []}
            )

            if suffix == "_bucket":
                le = labels.get("le")
                if le is not None:
                    upper = float("inf") if le == "+Inf" else float(le)
                    series["buckets"].append({
                        "le": None if upper == float("inf") else upper,
                        "cumulative_count": value,
                    })
            else:
                series[suffix[1:]] = value
            continue

        if raw_labels is None:
            values[name] = value
        elif name == "risk_decisions_total":
            decision = labels.get("decision")
            if decision:
                values[f"risk_decisions_total.{decision}"] = value

    def summarize_histogram(series: dict[str, Any]) -> dict[str, Any]:
        count = series.get("count")
        total = series.get("sum")
        return {
            "count": count,
            "sum_seconds": total,
            "mean_seconds": total / count if count else None,
            "bucket_upper_bounds_seconds": sorted(
                series.get("buckets", []),
                key=lambda item: float("inf") if item["le"] is None else item["le"],
            ),
        }

    def summarize_family(family: str) -> dict[str, Any]:
        series = histogram_samples.get(family, {})
        if not series:
            return {"status": "not_exposed"}

        result = {}
        for labels, sample in series.items():
            key = dict(labels).get("destination", "default")
            result[key] = summarize_histogram(sample)
        return result

    processing_series = summarize_family("transaction_processing_seconds")
    processing = processing_series.get("default", {"status": "not_exposed"})

    http_series = summarize_family("detector_riskforge_http_request_seconds")
    http = http_series.get("default", {"status": "not_exposed"})

    kafka = summarize_family("detector_kafka_publish_seconds")

    received = values.get("transactions_received_total")
    scored = values.get("transactions_scored_total")
    dlq = values.get("transactions_dead_lettered_total")

    counter_balance = None
    if None not in (received, scored, dlq):
        counter_balance = {
            "received_consumption_attempts": received,
            "scored_publications": scored,
            "dead_lettered_events": dlq,
            "scored_plus_dead_lettered": scored + dlq,
            "arithmetic_balance_matches": received == scored + dlq,
            "interpretation": (
                "Cumulative counter arithmetic only; not unique-event reconciliation. "
                "Retries, replays, in-flight events and failures around offset commits "
                "can cause these counters to diverge."
            ),
        }

    return {
        "counters": values,
        "snapshot_replays_total": values.get(
            "detector_request_snapshot_replays_total"
        ),
        "processing_histogram": processing,
        "riskforge_http_histogram": http,
        "kafka_publish_histograms": kafka,
        "counter_balance": counter_balance,
        "note": (
            "Counters and histograms are process-lifetime cumulative values, "
            "not benchmark deltas. Histogram buckets do not provide exact "
            "per-event P50/P95/P99."
        ),
    }

def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def model_evaluation() -> dict[str, Any]:
    path = ROOT / "riskforge/reports/model_benchmark/model_metrics.csv"
    rows = read_csv_rows(path)
    selected = [r for r in rows if r.get("partition") == "TEST" and r.get("model") == "xgboost"]
    if not selected:
        return {"status": "unavailable", "reason": f"Missing TEST/xgboost row in {path}"}
    row = selected[0]
    return {"status": "historical_offline_evaluation", "source": str(path.relative_to(ROOT)),
            "partition": row["partition"], "model": row["model"],
            "rows": int(row["rows"]), "fraud_cases": int(row["fraud_cases"]),
            "fraud_rate": float(row["fraud_rate"]),
            "pr_auc": float(row["pr_auc"]), "roc_auc": float(row["roc_auc"]),
            "brier": float(row["brier"]), "log_loss": float(row["log_loss"]),
            "not_measured_here": ["precision", "recall", "F1", "confusion_matrix",
                                  "threshold-specific false-positive/false-negative rates"],
            "reason": "This report contains aggregate ranking/calibration metrics, not row-level "
                      "test labels and predictions."}


def artifact_info() -> dict[str, Any]:
    if not ARTIFACT.is_file():
        return {"status": "missing", "path": str(ARTIFACT)}
    h = hashlib.sha256()
    with ARTIFACT.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return {"status": "present", "path": str(ARTIFACT.relative_to(ROOT)),
            "size_bytes": ARTIFACT.stat().st_size, "sha256": h.hexdigest()}


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = OUT_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    git_sha = run(["git", "rev-parse", "HEAD"])
    git_status = run(["git", "status", "--short"])
    health = get(HEALTH_URL)
    metrics_response = get(METRICS_URL)
    prom_targets = get(PROM_URL + "/api/v1/targets")
    prom_query = get(PROM_URL + "/api/v1/query?query=up")
    topics = run(["docker", "compose", "exec", "-T", "redpanda",
                  "rpk", "topic", "list", "--brokers", "redpanda:9092"])
    groups = run(["docker", "compose", "exec", "-T", "redpanda",
                  "rpk", "group", "describe", GROUP, "--brokers", "redpanda:9092"])
    docker_stats = run(["docker", "stats", "--no-stream", "--format",
                        "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.NetIO}}"])
    redis = run(["docker", "compose", "exec", "-T", "redis", "redis-cli", "PING"])
    db_ready = run(["docker", "compose", "exec", "-T", "riskforge-db",
                    "pg_isready", "-U", "riskforge", "-d", "riskforge"])
    artifact = artifact_info()

    if metrics_response.get("status") == 200 and "text" in metrics_response:
        detector_metrics = parse_prometheus(metrics_response["text"])
    else:
        detector_metrics = {"status": "unavailable", "detail": metrics_response}

    model = model_evaluation()
    target_data = prom_targets.get("data", {}).get("data", {})
    active_targets = target_data.get("activeTargets", []) if isinstance(target_data, dict) else []
    target_summary = [{"scrape_url": t.get("scrapeUrl"), "health": t.get("health"),
                       "last_error": t.get("lastError")}
                      for t in active_targets]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "read_only_snapshot",
        "safety": {"published_events": False, "container_restarts": False,
                   "database_writes": False, "redis_writes": False,
                   "kafka_offsets_reset": False, "fault_injection": False},
        "repository": {"head": git_sha.get("stdout"), "working_tree_status": git_status.get("stdout"),
                       "dirty": bool(git_status.get("stdout"))},
        "artifact": artifact,
        "riskforge_health": health,
        "detector_metrics": detector_metrics,
        "prometheus_targets": target_summary,
        "prometheus_up_query": prom_query,
        "kafka_topics": topics,
        "kafka_consumer_group": {"group": GROUP, **groups},
        "redis_ping": redis,
        "postgres_readiness": db_ready,
        "docker_resource_snapshot": docker_stats,
        "offline_model_evaluation": model,
        "review_queue": {
            "status": "not_measured",
            "reason": "Review endpoint requires reviewer authentication; this read-only runner "
                      "does not read secrets or make authenticated requests. DB table exists.",
            "endpoint": "GET /v1/reviews?status=PENDING"
        },
        "latency": {
            "processing": detector_metrics.get("processing_histogram"),
            "riskforge_http_request": detector_metrics.get("riskforge_http_histogram"),
            "kafka_publish": detector_metrics.get("kafka_publish_histograms"),
            "redis_stage_latency": "not_instrumented",
            "exact_per_event_p50_p95_p99": "not_measured"
        },
        "reliability": {
            "cumulative_counter_balance": detector_metrics.get("counter_balance"),
            "retry_rate": "not_instrumented",
            "duplicate_rate": "not_measured",
            "recovery_time": "not_measured",
            "dlq_reason_breakdown": "not_exposed_by_current_metrics"
        },
        "limitations": [
            "This is a point-in-time read-only snapshot, not a load test.",
            "Cumulative counters include activity since detector process start.",
            "Docker stats is a single snapshot, not peak/average resource usage under load.",
            "Consumer-group lag is a point-in-time observation.",
            "Offline model metrics are historical test-set results, not live-stream fraud labels.",
            "Processing, RiskForge HTTP request and Kafka publish histograms are cumulative; "
            "they are not benchmark deltas and do not provide exact per-event percentiles.",
            "Redis stage latency is not instrumented.",
            "No fault injection or sustained-load capacity claim is made."
        ]
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# FraudPulse measurement snapshot",
        "",
        f"- Generated: {report['generated_at_utc']}",
        f"- Mode: `{report['mode']}` (no events published; no application state changed)",
        f"- Git HEAD: `{report['repository']['head']}`",
        f"- Working tree dirty: `{report['repository']['dirty']}`",
        f"- Artifact SHA-256: `{artifact.get('sha256', 'unavailable')}`",
        "",
        "## Runtime",
        "",
        f"- RiskForge health: `{health.get('status', 'unavailable')}`",
        f"- Redis PING: `{redis.get('stdout', 'unavailable')}`",
        f"- PostgreSQL readiness: `{db_ready.get('stdout', 'unavailable')}`",
        f"- Kafka group: `{GROUP}`",
        f"- Kafka group describe exit: `{groups.get('returncode', 'unavailable')}`",
        "",
        "## Detector counters (cumulative)",
        "",
    ]
    rec = detector_metrics.get("counter_balance") or {}
    if rec:
        lines += [
            f"- Consumption attempts: {rec.get('received_consumption_attempts')}",
            f"- Scored publications: {rec.get('scored_publications')}",
            f"- Dead-lettered events: {rec.get('dead_lettered_events')}",
            f"- Arithmetic balance matches: `{rec.get('arithmetic_balance_matches')}`",
            f"- Interpretation: {rec.get('interpretation')}",
        ]
    else:
        lines.append("- Detector counters unavailable.")
    hist = detector_metrics.get("processing_histogram") or {}
    lines += ["", "## Processing histogram (cumulative)", "",
              f"- Count: {hist.get('count')}",
              f"- Mean observed processing time: {hist.get('mean_seconds')} seconds",
              "- Exact P50/P95/P99: not available from current histogram buckets."]
    http_hist = detector_metrics.get("riskforge_http_histogram") or {}
    kafka_hist = detector_metrics.get("kafka_publish_histograms") or {}

    lines += ["", "## Stage latency histograms (cumulative)", "",
              f"- RiskForge HTTP request count: {http_hist.get('count')}",
              f"- RiskForge HTTP request mean: {http_hist.get('mean_seconds')} seconds"]

    for destination in ("output", "dead_letter"):
        stage = kafka_hist.get(destination, {})
        lines.append(
            f"- Kafka {destination} publish count: {stage.get('count')}; "
            f"mean: {stage.get('mean_seconds')} seconds"
        )

    lines += [
        f"- Snapshot replays: {detector_metrics.get('snapshot_replays_total')}",
        "- Redis stage latency: not instrumented.",
        "- Exact stage P50/P95/P99: not available from cumulative histogram buckets."
    ]

    lines += ["", "## Offline model evaluation", "",
              f"- Status: `{model.get('status')}`"]
    if model.get("status") == "historical_offline_evaluation":
        lines += [f"- Test rows: {model['rows']}",
                  f"- Fraud cases: {model['fraud_cases']}",
                  f"- PR-AUC: {model['pr_auc']:.6f}",
                  f"- ROC-AUC: {model['roc_auc']:.6f}",
                  f"- Brier: {model['brier']:.6f}",
                  f"- Log loss: {model['log_loss']:.6f}"]
    lines += ["", "## Not measured in this snapshot", "",
              "- Sustained throughput and maximum capacity",
              "- Exact event-level latency percentiles",
              "- Redis stage latency",
              "- Retry, duplicate and DLQ reason rates",
              "- Recovery time under controlled failures",
              "- Authenticated review queue age and resolution metrics",
              "- Threshold-specific precision, recall, F1 and confusion matrix",
              "- Peak CPU/memory under sustained load",
              "", "See `report.json` for raw observations and limitations.", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"FraudPulse read-only measurement snapshot written to: {out_dir}")
    print(f"  {out_dir / 'summary.md'}")
    print(f"  {out_dir / 'report.json'}")
    print("No events published; no containers restarted; no application state modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
