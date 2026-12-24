# Streaming transaction contract

**Status:** source integration is present and all current-head GitHub Actions jobs pass. Real-model runtime verification remains pending.
**Compatibility target:** RiskForge's `behavioral-v1` feature contract.

This document defines the event, history and retry contracts between FraudPulse and the imported RiskForge source under `riskforge/`.

## Event envelope

Each transaction event must use this envelope. Field names match RiskForge's API request schema verbatim; FraudPulse does not maintain a second feature-name translation table.

```json
{
  "schema_version": "riskforge-transaction-v1",
  "transaction": {
    "TransactionID": "txn-000001",
    "TransactionDT": 1000000,
    "TransactionAmt": 125.50,
    "card1": 123456,
    "addr1": 315.0,
    "addr2": 87.0,
    "ProductCD": "W",
    "card6": "debit",
    "P_emaildomain": "example.com",
    "R_emaildomain": null,
    "C1": 1.0,
    "C2": 1.0,
    "C11": 2.0,
    "C13": 1.0,
    "D2": null,
    "D3": 0.0,
    "D4": 0.0,
    "D8": null,
    "D10": 0.0,
    "D11": 0.0,
    "D15": null
  }
}
```

Example values are illustrative only; they are not training data, production transactions or recommended defaults. Real inputs must come from a source that legitimately supplies the fields.

## Field rules

- `TransactionID`: non-empty stable string, maximum 64 characters; used for traceability and idempotency.
- `TransactionDT`: non-negative integer elapsed seconds on the same relative time scale used by RiskForge's offline IEEE-CIS feature pipeline. It is not Unix epoch time or an ISO timestamp. All producers feeding one topic must use the same relative time scale. The demo generator starts at `GENERATOR_START_DT` (default `1000000`) and increments it per event. When restarting against retained Redis history, advance `GENERATOR_START_DT` beyond the last emitted value.
- `TransactionAmt`: non-negative finite amount.
- `card1`: required integer card entity key.
- `addr1` and `addr2`: nullable numeric address entity keys.
- `ProductCD`, `card6`, `P_emaildomain`, `R_emaildomain`: nullable categorical values.
- `C1`, `C2`, `C11`, `C13`, `D2`, `D3`, `D4`, `D8`, `D10`, `D11`, `D15`: nullable finite numeric values.
- Unknown fields are rejected. Missing optional values remain missing; do not replace them with invented zeros or synthetic categories.

The Python validator in `services/riskforge_contract.py` and the Rust detector apply matching transport checks. RiskForge performs its own strict API validation as the final authority.

## Ordering and Redis history

RiskForge derives behavioral features from strictly prior transactions keyed by `card1` and the pair `(addr1, addr2)`. FraudPulse stores sorted sets:

- `riskforge:v1:card1:{card1}`
- `riskforge:v1:address:{addr1}:{addr2}`

Each score is `TransactionDT`; each member is a serialized transaction row containing `TransactionID`, `TransactionDT`, `TransactionAmt`, `card1`, `addr1` and `addr2`.

For a current timestamp `t`, the detector reads only:

`t - 86400 < TransactionDT < t`

The upper bound is exclusive, so same-timestamp events cannot see one another and a retry cannot include its own event in its history. Card and address histories are unioned and deduplicated by `TransactionID`.

**The input topic must have exactly one partition.** Compose creates `raw-transactions` with one partition and the Rust detector checks this at startup. The detector maintains a Redis-backed global `TransactionDT` watermark for successfully scored events. A new event with a timestamp lower than that watermark is dead-lettered before inference; equal timestamps are allowed and remain mutually invisible to one another under the strict-prior query. The watermark advances only after RiskForge returns a valid decision. A previously persisted request snapshot bypasses the late-event check so a retry after inference, output publication or offset-commit failure can reuse its original request safely. The single partition and single consumer serialize watermark checks and updates; this is not a multi-partition or multi-consumer ordering guarantee. Producers should still publish non-decreasing timestamps. Replaying older events while retaining Redis state will send them to the DLQ; clear or restore the corresponding stream state deliberately before a full historical replay.

RiskForge rejects requests containing more than 2,000 history rows. FraudPulse checks each Redis source before loading it, then checks the deduplicated union. It dead-letters an over-limit event rather than silently truncating history and changing model features.

After a successful score, the detector writes the current transaction to Redis before publishing output. Sorted-set writes are idempotent for the same serialized member. Redis history keys are retained for 48 hours, while queries use the exact 24-hour lookback.

## Retry and idempotency contract

The detector sends a stable `Idempotency-Key` derived from `TransactionID` to RiskForge.

Before the first inference request, it stores the exact transaction-plus-history request body in Redis with a seven-day TTL. A retry reuses that snapshot instead of rebuilding history from a potentially changed Redis state. This prevents the same idempotency key from being sent with a different request body after a transient failure or a publish/commit retry.

After a successful output publish and Kafka offset commit, the snapshot is deleted. If deletion fails, its TTL is the cleanup fallback.

HTTP handling:

- Permanent 4xx responses, including 400, 401, 403, 404, 409 and 422, are dead-lettered with a bounded response detail.
- 408, 425 and 429 are treated as retryable.
- 5xx and transport errors are retryable; the input offset is not committed.
- A failed inference never becomes a fabricated ALLOW decision.

If output publication succeeds but input-offset commit fails, Kafka can redeliver the event and the output may be duplicated. Downstream consumers should deduplicate by transaction key. FraudPulse does not claim exactly-once delivery.

## Streaming and CSV tools

- `stream-tools/generate_transactions.py` emits synthetic events using the same RiskForge v1 schema. Synthetic anomaly settings are demo inputs, not ground-truth fraud labels or model evaluation.
- `stream-tools/publish_csv.py` accepts CSV files with RiskForge v1 field names, caps reads at 10 MiB, validates every row and requires non-decreasing `TransactionDT`. It publishes rows in file order to the same single-partition input topic.
- The old reference engine's `transaction_id,user_id,amount,location` CSV format is rejected because it does not contain RiskForge's required feature inputs.
- `stream-tools/consume_stream.py` observes processed and dead-letter topics.

## Decision response

RiskForge returns the calibrated probability, `ALLOW` / `REVIEW` / `BLOCK` decision, model/feature/policy versions and separate model-signal and decision-rule explanations. The stream consumer preserves the full response under `risk_assessment`; it does not recreate model features, calibration or policy logic.

## Required verification

Before deployment readiness can be claimed, verify:

1. Contract validation rejects missing required fields, unknown fields, invalid types, non-finite values and transaction IDs over 64 characters.
2. Optional categorical and C/D missing values remain missing.
3. Redis history excludes current and future timestamps and matches RiskForge's exact lower-boundary behavior.
4. The Redis timestamp watermark allows equal timestamps, rejects older new events, and does not reject a retry with an already persisted request snapshot.
4. Same-timestamp events cannot see one another.
5. Card and address histories are deduplicated.
6. Missing address values do not collapse unrelated transactions into a shared address key.
7. Request snapshots remain stable across transient retries and concurrent processing.
8. History over 2,000 rows is dead-lettered rather than truncated.
9. Permanent 4xx responses are dead-lettered while 408/425/429/5xx remain retryable.
10. Artifact mismatch prevents API startup and never triggers a fallback model.
11. ALLOW / REVIEW / BLOCK boundaries match the frozen policy.
12. Offline/API parity is demonstrated with the authorized serving artifact and matching inputs.
13. Docker images build, Compose starts, migrations apply, and a live Kafka-to-Redis-to-RiskForge-to-output event completes.

## Implementation status

The integration branch contains:

- The exact 156-file RiskForge source snapshot under `riskforge/`, imported from commit `86a6510219bae7b9b3ea2782c7a14f99243ec8c8`.
- The original FraudPulse Rust detector and Python transport validator, extended with transaction ID limits, single-partition enforcement, a Redis-backed monotonic timestamp watermark, request snapshots, history bounds and permanent API error handling.
- Local RiskForge API and frontend Docker builds, with an Nginx same-origin proxy.
- Opt-in synthetic generation, bounded CSV publishing, a stream observer and provisioned Prometheus/Grafana monitoring.
- Separate RiskForge CI for backend tests, PostgreSQL migrations, frontend tests/build and browser review E2E, plus FraudPulse image-build CI.

The latest verified GitHub Actions runs for the prior integration head passed all eight jobs: FraudPulse contract tests, Rust tests, Redpanda/Redis integration smoke, Compose validation and all service-image builds; RiskForge backend/migration tests, frontend tests/build and browser review E2E. The timestamp-watermark change must pass its own new-head CI run before it is considered verified.

An integration smoke suite starts real Redpanda and Redis with a deterministic RiskForge HTTP stub. It verifies processed output, card/address history inclusion and permanent-422 dead-lettering through the Rust detector. This does not verify the actual RiskForge model or serving artifact. Still outstanding: full Compose startup with the authorized artifact, real RiskForge inference, ALLOW/REVIEW/BLOCK behavior, and offline/API parity. Do not describe this project as deployment-ready until those checks pass.
