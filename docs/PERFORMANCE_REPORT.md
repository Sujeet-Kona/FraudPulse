# Performance report

**Status: controlled local real-model streaming benchmark completed; full performance characterization remains incomplete.**

A controlled 360-event benchmark was executed against the integrated local FraudPulse runtime on 2026-12-25. The Rust detector called the RiskForge scoring API, with the mounted serving artifact verified against its configured SHA-256. This is a short rate-controlled test, not a sustained-load or production-capacity benchmark.

## Controlled local streaming benchmark

### Test provenance

| Property | Recorded value |
|---|---|
| Repository HEAD recorded after benchmark | `daed14cba43432ce930a2b1844530e8516c8e759` |
| Benchmark date | 2026-12-25 |
| Test events | 360 synthetic transactions |
| Batch design | 40 events × 3 repetitions × 3 rates |
| Requested input rates | 2, 5 and 10 events/second |
| Detector | Rust streaming detector |
| Scoring service | Integrated RiskForge API |
| Model version | `xgb-001` |
| Feature version | `behavioral-v1` |
| Model artifact SHA-256 | `b6dd06fd9b5770e74ab1f02415a93c74ba2cbb3b7c4ab97aa3f66123959f77ca` |
| Artifact verification | Host file, container mount and configured SHA-256 matched |
| Kafka-compatible broker | Redpanda `v24.3.7` |
| Redis | `7.4-alpine` |
| Python producer | Python 3.13.9, confluent-kafka 2.16.2 |

Host CPU, RAM, OS details, container image digests and complete dependency lock versions were not recorded as part of this run.

### Results

| Requested rate | Events scored | DLQ | Median end-to-end throughput | Median detector processing average |
|---:|---:|---:|---:|---:|
| 2 events/s | 120/120 | 0 | 2.029 events/s | 48.164 ms |
| 5 events/s | 120/120 | 0 | 4.991 events/s | 48.841 ms |
| 10 events/s | 120/120 | 0 | 9.720 events/s | 34.143 ms |
| **Total** | **360/360** | **0** | — | — |

Throughput is measured from the start of publishing a batch until the detector counters show that all events have been scored. It includes producer scheduling, publishing and detector completion; it is not an isolated detector-capacity measurement.

Detector processing averages come from per-batch deltas of the Prometheus `transaction_processing_seconds` histogram. This metric covers the detector's processing path, including Redis and RiskForge HTTP interaction and Kafka output publishing. It is not model-only inference latency.

### Histogram p95 bucket observations

| Requested rate | Observed p95 bucket upper bound |
|---:|---:|
| 2 events/s | <= 100 ms |
| 5 events/s | <= 100 ms |
| 10 events/s | <= 50 ms |

These are histogram bucket upper bounds, not exact p95 estimates. Exact p50, p95 and p99 values cannot be recovered from the currently configured histogram buckets.

### Decision distribution

| Decision | Count |
|---|---:|
| ALLOW | 97 |
| REVIEW | 65 |
| BLOCK | 198 |
| **Total** | **360** |

These are model decisions on synthetic transactions. The generator's anomaly-injection probability is not a ground-truth fraud label. These counts must not be interpreted as fraud precision, recall, F1 or classification accuracy.

### Validation checks

- All nine batches completed.
- All 360 published events were received and scored.
- Zero benchmark events were dead-lettered.
- Per-batch received, scored and DLQ counters reconciled.
- Decision counter totals matched scored-event deltas.
- Histogram observation counts matched scored-event deltas.
- Generated transaction timestamps were placed above the existing Redis watermark.
- The Redis watermark and Kafka state were not reset for this benchmark.
- The serving artifact checksum matched on the host and inside the RiskForge container.

### Limitations

This benchmark does not establish maximum throughput, sustained-load capacity, production scalability or behavior under concurrent detector consumers.

The following measurements remain outstanding:

- Sustained-load and recovery testing.
- Exact end-to-end per-event latency and exact p50/p95/p99.
- CPU, memory and Redis resource utilization during load.
- Kafka consumer lag and broker resource utilization.
- Dedicated RiskForge HTTP and model-only inference latency.
- Retry, duplicate-output and transient-failure rates under load.
- Database and review-UI performance.
- Reproducible host and container environment metadata.

The tested rates are controlled input rates, not saturation points. No production-capacity estimate should be inferred from this local test.



## What must be measured

| Layer | Required measurement | Important boundary |
|---|---|---|
| Producer / Redpanda | Accepted events/s, publish errors, broker resource use | Record producer rate, batch settings and broker version |
| Rust detector | Consumed/scored events/s, processing p50/p95/p99, CPU and RSS | Include the full Redis + HTTP + Kafka output path |
| Redis | Read/write latency, command rate, memory, key cardinality | Include card/address overlap and history retention |
| RiskForge API | Inference p50/p95/p99, throughput, errors, CPU/RSS | Use the actual pinned model artifact; stub latency is not model latency |
| End-to-end | Input-to-processed-topic p50/p95/p99 and sustained throughput | Correlate events with stable IDs; account for at-least-once duplicate output |
| Kafka | Consumer lag, partition throughput, broker storage | Current design intentionally uses one input partition and one detector consumer |
| Database / review UI | API query latency and review action latency | Exercise realistic row counts and indexes |

## Required benchmark protocol

1. Record the exact Git commit, container image digests, host CPU/RAM, OS, Docker version, Redpanda/Redis/PostgreSQL versions, model artifact SHA-256 and Python/Rust dependency versions.
2. Start from a clean, isolated Compose project and empty test volumes. Use synthetic test data only; never benchmark with production cardholder data.
3. Run a warm-up phase, then at least three measured runs at several fixed input rates. Keep the event mix, history cardinality, transaction timestamps and model artifact constant.
4. Measure throughput and p50/p95/p99 latency at the producer, detector and output boundary. Record retries, DLQ counts, duplicates, Kafka lag, CPU, memory and Redis memory.
5. Repeat with the actual RiskForge model. A deterministic HTTP stub is suitable for contract/failure tests but cannot support model performance claims.
6. Run sustained-load and recovery scenarios separately. Do not increase input partitions or detector concurrency without revalidating point-in-time history correctness and timestamp ordering.
7. Publish raw results, exact commands, environment details and limitations alongside any summary statistics.

## Current architecture constraints affecting scale

- The input topic is required to have exactly one partition and the detector uses one consumer group/consumer. This serializes the global TransactionDT watermark and Redis history admission logic, but caps parallel consumption.
- Redis stores per-card and, when available, per-address sorted-set history. Request snapshots are retained for up to seven days to make retries use the same inference request.
- The detector makes one synchronous RiskForge HTTP request per transaction. No batching or parallel scoring is implemented; adding either requires a point-in-time ordering and retry design.
- Processing is at-least-once at the Kafka output boundary. A successful output publish followed by a failed input offset commit can result in a duplicate output.
- Current Prometheus metrics do not expose dedicated Kafka lag, Redis latency, RiskForge HTTP latency, or model-only inference latency.

## Sign-off criteria

A performance claim may be added only after the benchmark is run against a pinned commit and the actual model artifact, with reproducible raw measurements. Report sustained throughput, latency percentiles, resource use, error/retry/DLQ rates and the test environment. Do not extrapolate production capacity from a laptop or CI runner.
