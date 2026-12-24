# Reliability and failure-mode contract

**Status:** describes the current source behavior. The CI broker smoke test uses real Redpanda and Redis with a deterministic HTTP stub; it is not a real-model or full production recovery test.

## Processing and commit boundary

The Rust detector uses one Kafka input partition and one consumer group. It disables automatic offset commits. The intended successful path is:

1. Validate the input envelope.
2. Load or persist the exact transaction-plus-history request snapshot in Redis.
3. Call RiskForge with an idempotency key derived from TransactionID.
4. Validate the returned decision band.
5. Advance the Redis timestamp watermark and persist the current transaction in Redis history.
6. Publish the scored event to the processed topic.
7. Commit the input offset.
8. Delete the request snapshot; its seven-day TTL is the cleanup fallback.

The input topic's single partition and one detector consumer serialize event admission and timestamp-watermark updates. This is not a horizontally scalable multi-partition design.

## Failure behavior in the current implementation

| Failure | Current behavior |
|---|---|
| Invalid JSON or invalid event contract | Publish bounded diagnostic record to DLQ, then commit the input message |
| Permanent RiskForge 4xx (excluding 408/425/429) | Publish diagnostic record to DLQ, then commit |
| RiskForge 408, 425, 429 or 5xx | Return an error without committing; container restart policy is expected to restart the detector |
| RiskForge transport failure or timeout | Return an error without committing; message is eligible for redelivery |
| Invalid successful response / unknown decision | Fail processing without committing |
| Redis read/write failure | Fail processing without committing |
| Output publish failure | Fail without committing; request snapshot remains for retry |
| Input commit failure after output publish | Redelivery may publish a duplicate output |
| Snapshot deletion failure after commit | Log the cleanup failure; seven-day TTL is the fallback |

The detector does not claim exactly-once delivery. Consumers of the processed topic should deduplicate by transaction ID or another stable event key.

## State and retention

- Request snapshots are stored for up to seven days to preserve the exact request body across retries.
- Card/address history uses sorted sets, is queried over the strict prior 24-hour window, and is retained for 48 hours.
- Per-key or deduplicated history above RiskForge's 2,000-row limit is dead-lettered rather than truncated.
- The Redis global TransactionDT watermark advances after a valid RiskForge decision. New events older than the watermark are dead-lettered; equal timestamps are allowed. A previously persisted request snapshot bypasses this admission check so a retry can complete safely.
- The watermark has no TTL. A full historical replay with retained Redis state will reject older timestamps; coordinate state reset/recovery deliberately.

## Known gaps

- No dedicated retry queue or exponential backoff scheduler exists. Retryable failures rely on the uncommitted Kafka message and process/container restart behavior.
- Recovery behavior has not been exhaustively tested for Redis loss, Kafka broker loss, process restarts, rebalances, or repeated publish/commit failures.
- The Redis watermark is designed around the configured single-partition/single-consumer flow. Do not increase input partitions or run independent consumer groups against shared history without redesigning ordering and state coordination.
- The CI integration test uses a deterministic HTTP stub. Real artifact inference, full Compose operation and real-model recovery remain unverified.

Do not describe the pipeline as exactly-once, horizontally scalable, or production-ready until the corresponding guarantees are implemented and demonstrated.
