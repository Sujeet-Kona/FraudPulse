# FraudPulse integration audit

**Status:** inspection only; no application code has been copied or changed.
**Target branch:** `integration/riskforge-ml`
**Target repository:** `Sujeet-Kona/FraudPulse`

## Repositories and inspected revisions

| Repository | Ref inspected | Relevant source |
|---|---|---|
| `jbhavya876/realtime-fraud-detection-engine` | `main`, tree `062b02421c7c522a3968f92524314f4c93a05a74` | Rust Kafka detector, Python ML API, generator, Docker Compose, CI |
| `Sujeet-Kona/RiskForge` | `main`, commit `86a6510219bae7b9b3ea2782c7a14f99243ec8c8` | 28-feature contract, point-in-time feature builder, frozen artifact loader, calibration, policy, explanations |
| `Sujeet-Kona/FraudPulse` | `main`, initial commit `b682fb817aa8f847e20d84bd3a9854ee83309e9d` | Empty project README |

## Architecture to preserve

FraudPulse should retain the original engine's service boundaries and runtime topology:

- Redpanda/Kafka as the transaction event broker.
- Rust detector as the stream consumer and orchestration process.
- Redis as the shared state store.
- Python FastAPI as the ML inference service.
- Existing Streamlit operations UI.
- Prometheus and Grafana observability.
- Docker Compose as the local orchestration entry point.

The integration should upgrade the ML service and the event/state contract, not replace the stack with RiskForge's separate API/database/frontend architecture.

## Blocking compatibility findings

### 1. The transaction schemas are not compatible

The original Rust detector sends only amount, user average, location mismatch and international flags. Its Python ML service constructs a five-column frame:

`amount`, `user_avg_amount`, `amount_ratio`, `location_mismatch`, `is_international`.

RiskForge's frozen model contract has 28 different features:

- 13 behavioral features, including amount, log amount, temporal buckets, card history and address history.
- 4 categorical features: `ProductCD`, `card6`, `P_emaildomain`, `R_emaildomain`.
- 11 selected C/D features.

The original payload cannot be passed to the RiskForge model. Renaming columns or filling the missing 28-feature contract with arbitrary defaults would be invalid and could produce misleading scores.

### 2. Point-in-time history is missing from the original event stream

RiskForge's feature builder requires transaction elapsed time and entity keys (`card1`, `addr1`, `addr2`) plus strictly prior transaction history. It rejects history rows whose `TransactionDT` is equal to or later than the current transaction.

The original event contains a wall-clock ISO timestamp, user ID, amount and location. Redis currently stores user profiles, not the card/address transaction history needed by RiskForge.

A compatible integration therefore needs a deliberate event-contract extension and bounded Redis history retrieval. The history query must exclude equal timestamps, not merely process events in arrival order; otherwise same-timestamp events can leak into one another's features.

### 3. The actual RiskForge serving artifact is not in the repository

RiskForge's serving bundle is written to `artifacts/serving/riskforge_serving_artifact.joblib`, and `artifacts/` is gitignored. The raw IEEE-CIS data and processed parquet files are also gitignored. The GitHub tree contains the build script and inference source, but not the trained serving artifact or source data.

The inference service must not train at startup or silently fall back to the original five-feature model. A real RiskForge artifact, built from the locked data and matching library versions, is required before the integrated API can return RiskForge predictions.

### 4. Dependency compatibility needs an explicit resolution

The original engine uses Python 3.9 and XGBoost 1.7.6. RiskForge pins Python 3.12-era packages, including XGBoost 3.4.1, scikit-learn 1.9.1, pandas 3.1.0 and joblib 1.6.0. The serialized artifact is version-guarded. The integrated ML image must use the exact compatible runtime versions recorded in the artifact; blindly merging the two requirements files is unsafe.

### 5. Source license is not verified

The original engine README says MIT, but the inspected GitHub repository metadata reports no license and the inspected tree contains no `LICENSE` file. A README statement alone is not a substitute for the actual license grant. Do not copy or redistribute its source into FraudPulse until the owner confirms permission or supplies the applicable license. This does not prevent an independently authored implementation based on documented interfaces and general architecture concepts.

## Existing engine defects to account for

These were found in the inspected source and should be addressed only with focused tests:

- Rust Compose service runs `rust-detector/src/main.rs`, not the Python `detector.py` described in parts of the README.
- The Rust consumer logs inference results but does not publish the documented `processed-transactions` output topic.
- The Rust detector does not currently send the README's described velocity or amount-anomaly rules.
- The Python detector overwrites rule-based fraud state with the ML result and treats ML errors as non-fraud in the inspected implementation.
- The Compose ML service does not set `INTERNAL_API_KEY`; the original ML API's key check is conditional, so it is effectively unauthenticated in that configuration. The batch endpoint also lacks that dependency.
- Artifact integrity checks in the original ML service are skipped when expected hashes are unset.
- The original CI builds images and starts Compose, but does not establish model/API correctness or automated regression coverage.

## Proposed integration sequence

1. Resolve source-license permission and obtain the actual RiskForge serving artifact (or confirm a reproducible, permitted build path with the required data available outside Git).
2. Define and test a versioned transaction event schema carrying the RiskForge raw fields and a trustworthy elapsed-time field.
3. Add bounded, strictly-prior card/address history retrieval through the existing Redis service boundary.
4. Add a RiskForge adapter in the existing FastAPI ML service that calls the frozen feature builder, artifact, calibrator, decision policy and explanation path. Keep the original endpoint only as an explicitly separate compatibility path if needed; never silently mix feature contracts.
5. Update the Rust detector to send the new contract and handle ALLOW/REVIEW/BLOCK without treating an ML outage as an ALLOW.
6. Adapt generator and UI inputs so test events actually satisfy the new schema; label synthetic/demo data clearly and do not claim it is equivalent to the IEEE-CIS evaluation.
7. Add unit and contract tests for feature order, history boundaries, missing fields, artifact/version mismatch, policy thresholds, service errors and old API compatibility.
8. Verify the full Compose path and CI. Record only checks that actually ran.

## Non-goals

- Do not replace Kafka/Redpanda, Redis, Rust, FastAPI, Streamlit, Prometheus, Grafana or Compose.
- Do not retrain or tune RiskForge's locked model as part of the integration.
- Do not fabricate IEEE-CIS features, performance metrics or model artifacts.
- Do not remove existing behavior until an equivalent, tested replacement is in place.
- Do not merge directly into `main` during development; use this integration branch and review the resulting commits.

## Verification status

No tests, container builds or live Kafka/Redis integration runs have been performed in this audit-only commit. This document records source inspection findings, not runtime verification.
