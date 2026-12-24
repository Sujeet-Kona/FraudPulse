# Observability

**Status:** detector metrics and a provisioned Grafana dashboard are present. This is a source/configuration review; metrics have not yet been validated against a full real-model runtime.

## Implemented detector metrics

The Rust detector exposes Prometheus text metrics at `/metrics` on port 8001:

| Metric | Type | Meaning |
|---|---|---|
| `transactions_received_total` | Counter | Messages consumed from the input topic |
| `transactions_scored_total` | Counter | Successful RiskForge scoring and output path |
| `transactions_dead_lettered_total` | Counter | Malformed events and permanent RiskForge rejections sent to DLQ |
| `risk_decisions_total{decision}` | Counter vector | RiskForge decisions by ALLOW/REVIEW/BLOCK band |
| `transaction_processing_seconds` | Histogram | Detector end-to-end processing time |

Prometheus scrapes `detector:8001` every five seconds. Grafana provisions the Prometheus datasource and the FraudPulse Streaming Overview dashboard. Dashboard panels cover received/scored/DLQ counts, input rate, decision rates and detector processing p95.

## Interpretation and limitations

- Metrics are emitted by the Rust detector, not by the RiskForge API or PostgreSQL.
- `transaction_processing_seconds` measures the detector's end-to-end path; it is not a dedicated model-inference latency measurement.
- A process crash or retryable failure can leave an input message uncommitted. There is no dedicated retry/failure counter in the current metric set.
- Kafka consumer lag, Redis operation errors/latency, RiskForge HTTP latency/error classes, database health, frontend errors and review-workflow activity are not currently exposed as dedicated Prometheus metrics.
- A zero decision rate does not by itself distinguish idle input, a stalled detector, or a failing downstream dependency; correlate counters with service logs and container health.
- Avoid adding transaction IDs, card identifiers, email domains or other high-cardinality/sensitive labels.

## Runtime acceptance still required

With the full stack running, verify that each counter changes after controlled transactions, each decision label appears only for actual RiskForge responses, histogram buckets advance, Prometheus reports the detector target as UP, and Grafana panels query those live series. Repeat with a permanent API rejection and a transient failure. Do not populate dashboards with fabricated values or claim runtime verification from JSON validation alone.
