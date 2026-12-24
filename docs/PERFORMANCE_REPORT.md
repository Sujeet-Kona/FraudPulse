# Performance report

**Status: not measured for the integrated FraudPulse runtime.** No throughput, latency, CPU, memory, Kafka-lag or real-model inference figures are claimed in this report. CI image builds and the contract smoke test are correctness checks, not performance benchmarks.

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
