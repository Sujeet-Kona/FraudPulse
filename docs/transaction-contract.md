# Streaming transaction contract

**Status:** integration code is on `main`; runtime compatibility is pending Docker image and end-to-end verification.
**Compatibility target:** RiskForge feature contract `behavioral-v1`.

This document defines the minimum event and state contract needed to connect the existing stream processor to RiskForge without replacing the service topology.

## Event envelope

Each transaction event must carry a stable transaction identifier and the raw fields required by RiskForge. Field names intentionally match RiskForge's existing API contract so a translation layer does not silently redefine model features.

```json
{
  "schema_version": "riskforge-transaction-v1",
  "transaction": {
    "TransactionID": "txn-000001",
    "TransactionDT": 1700000000,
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

The example values are illustrative only; they are not a training row, a production transaction, or recommended defaults. Real inputs must come from a source that legitimately supplies these fields.

## Field rules

- `TransactionID`: non-empty stable identifier; used for deduplication and traceability.
- `TransactionDT`: non-negative elapsed seconds on the same time scale as the RiskForge training data. Wall-clock ISO timestamps cannot be substituted without a verified conversion.
- `TransactionAmt`: non-negative finite amount.
- `card1`: required card entity key.
- `addr1` and `addr2`: nullable address entity keys.
- `ProductCD`, `card6`, `P_emaildomain`, `R_emaildomain`: nullable categorical values.
- `C1`, `C2`, `C11`, `C13`, `D2`, `D3`, `D4`, `D8`, `D10`, `D11`, `D15`: nullable finite numeric values.
- Unknown fields should be rejected at the API boundary rather than silently ignored.
- Missing optional values must remain missing; do not replace them with invented zeros or synthetic categories.

## History state in the existing Redis service

RiskForge computes behavioral features from prior transactions keyed by `card1` and by the pair `(addr1, addr2)`. A compatible Redis representation can use sorted sets:

- `riskforge:v1:card1:{card1}`
- `riskforge:v1:address:{addr1}:{addr2}`

Each sorted-set score is `TransactionDT`; each member is a serialized history row containing `TransactionID`, `TransactionDT`, `TransactionAmt`, `card1`, `addr1` and `addr2`.

For a current timestamp `t`, fetch only rows with:

- `t - 86400 < TransactionDT < t` for the 24-hour feature window.
- The feature builder then derives the 1-hour subset using its own locked boundary semantics.

The upper bound must be exclusive. FraudPulse may persist a scored event before a later event with the same timestamp arrives, but the exclusive upper bound ensures that event is still excluded from the later event's history. Arrival order therefore cannot let one same-timestamp transaction influence another.

After successful scoring, FraudPulse inserts the current transaction into the relevant history sets before publishing the scored output. Redis sorted-set writes are idempotent for the same serialized transaction. If output publication fails and Kafka redelivers the input, the strict timestamp bound excludes the current event from its own history. History retention and cleanup must preserve all records that can affect the next score. Redis key construction must handle missing address values without collapsing unrelated entities into one key.

## Decision response

The ML service should return RiskForge's calibrated probability, decision band, model/feature/policy versions, and separate model-signal explanations and decision-rule explanation. The stream consumer must preserve the distinction between:

- `ALLOW`: below the review threshold.
- `REVIEW`: at or above review and below block.
- `BLOCK`: at or above block.

A failed ML request is an error / unavailable decision, not an `ALLOW`. Existing rule signals must not be overwritten by an ML response.

## Required tests before implementation is considered compatible

1. Contract validation rejects missing required identifiers and unknown fields.
2. Optional categorical and C/D missing values remain missing.
3. History query excludes the current timestamp and all future timestamps.
4. Two events with equal `TransactionDT` cannot see one another.
5. One-hour and 24-hour lower-boundary behavior matches RiskForge's feature builder exactly.
6. Card and address histories are deduplicated when a row is present in both sets.
7. Missing address keys do not share history with other missing-address transactions.
8. Duplicate transaction IDs are idempotent and do not inflate counts.
9. Artifact/library mismatch prevents startup and never triggers a fallback model.
10. ALLOW / REVIEW / BLOCK boundaries match the frozen policy at 0.075 and 0.110.
11. ML timeout and non-2xx responses cannot be interpreted as ALLOW.
12. Offline/API parity is demonstrated using a real, authorized serving artifact and matching feature inputs.

## Important limitation

The original generator emits a different synthetic schema and does not contain these RiskForge fields. It cannot become a valid RiskForge data source by assigning random values to the missing columns. A generator change must use a clearly labeled, valid fixture source or a documented synthetic distribution; synthetic demo results must not be presented as IEEE-CIS evaluation results.

## Implementation status

The following integration path is present on `main`:

- `services/riskforge_contract.py` validates the versioned event envelope and rejects unknown fields, invalid types and non-finite values.
- `rust-detector/src/main.rs` consumes the raw Kafka topic, retrieves card/address history from Redis, deduplicates the union by transaction ID, and uses an exclusive current-timestamp upper bound.
- The detector calls the RiskForge `POST /v1/risk/score` endpoint with the current event and prior history. RiskForge remains the authority for the 28-feature builder, calibration, policy and TreeSHAP explanation.
- The detector persists the scored transaction to Redis before publishing the complete score response. Redis sorted-set writes are idempotent for the same serialized transaction; retries continue to exclude the current timestamp from their own history. The Kafka offset is committed only after output publication succeeds.
- Malformed JSON, contract-invalid events, and RiskForge HTTP 4xx request rejections are published to `fraudpulse-dead-letter` with source coordinates, an error reason, and the original payload hex-encoded. Their source offsets are committed only after the dead-letter publish succeeds. RiskForge 5xx responses and transport failures remain uncommitted for retry.
- RiskForge requests carry a stable `Idempotency-Key`; the mounted artifact is SHA-256 checked before the RiskForge API starts.
- `docker-compose.yml` defines Redpanda, Redis, PostgreSQL, RiskForge and the Rust detector. RiskForge source is pinned to the owner's repository commit in `Dockerfile.riskforge`.

The original reference engine's source is not copied; its topology is used as a design reference. The original synthetic generator is intentionally not wired into this pipeline because it does not produce the RiskForge event schema.

**Verified in GitHub Actions:** Python contract tests, Rust `cargo check`, Rust unit tests, and Docker Compose configuration validation passed on the reliability-hardening commit. **Not yet verified:** Docker image builds, model artifact loading in the container, migrations, live Redis/Kafka behavior, and end-to-end inference using a valid source event. The dead-letter path and retry ordering have unit/CI coverage for pure validation and encoding helpers, but still require a live broker integration test. Same-timestamp exclusion is implemented through the exclusive Redis query bound; it still needs a dedicated integration regression test. This project must not be described as deployment-ready until those checks pass.
