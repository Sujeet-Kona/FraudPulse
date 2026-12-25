# FraudPulse integration source manifest

## Imported RiskForge snapshot

- Upstream repository: https://github.com/Sujeet-Kona/RiskForge
- Exact upstream commit: `86a6510219bae7b9b3ea2782c7a14f99243ec8c8`
- Imported tracked files: 156
- Destination: `riskforge/`
- Import method: source file contents preserved as a snapshot; existing FraudPulse files were not overwritten.

The imported snapshot includes the RiskForge API, model and feature code, policy, explainability, tracking, scripts, reports, Alembic migrations, frontend, tests, docs, and configuration.

## Original streaming-engine reference

- Reference repository: https://github.com/jbhavya876/realtime-fraud-detection-engine
- Reference commit inspected: `062b02421c7c522a3968f92524314f4c93a05a74`
- Its streaming architecture informed the FraudPulse design.
- Its repository did not contain a verified LICENSE file at the inspected revision. Its source files are therefore not copied into FraudPulse. Components that are needed will be independently implemented against FraudPulse's versioned RiskForge event contract rather than copying the reference implementation.

## Runtime artifact

The RiskForge serving artifact is intentionally not part of this source snapshot. The Compose service expects the user-provided file at:

`artifacts/serving/riskforge_serving_artifact.joblib`

Expected SHA-256:

`b6dd06fd9b5770e74ab1f02415a93c74ba2cbb3b7c4ab97aa3f66123959f77ca`

The artifact must be present locally before the RiskForge container can start. It is excluded from Git and Docker build context; Compose mounts it read-only at runtime.

## Integration status

This manifest records source preservation, not a production-readiness claim. The local Docker build, migrations, model-artifact loading, broker/Redis integration, and end-to-end scoring must pass before deployment readiness is claimed.

## Original engine component mapping

The original repository was inspected at `062b02421c7c522a3968f92524314f4c93a05a74`. Its old event schema and five-feature model are not compatible with RiskForge's locked request contract. The following responsibilities are retained through FraudPulse-native implementations rather than copied source:

| Original component | FraudPulse implementation | Reason |
|---|---|---|
| `generator.py` | `stream-tools/transaction_events.py` and `generate_transactions.py` | Generates the versioned RiskForge v1 event contract, not the old user-profile schema. |
| `consumer.py` | `stream-tools/consume_stream.py` | Observes processed and dead-letter topics. |
| `detector.py` and original Rust detector | `rust-detector/src/main.rs` | Rust is the single streaming orchestrator; the old Python detector's heuristic/ML path is not duplicated. |
| `ml_service.py` | `riskforge/app/`, `riskforge/ml/`, `riskforge/policy/`, `riskforge/explain/`; `stream-tools/publish_csv.py` | RiskForge replaces the old model service; bounded CSV files are validated and streamed through the same RiskForge v1 contract. |
| `app.py` | `riskforge/frontend/` served by `Dockerfile.frontend` | The React review console replaces the old Streamlit dashboard and calls the RiskForge API through a same-origin proxy. |
| `setup_redis.py` | Rust detector Redis history writer | The old user-profile keys are incompatible with RiskForge's card/address point-in-time history contract. |
| `train_model.py` | `riskforge/scripts/` and `riskforge/ml/` | The complete RiskForge chronological training/evaluation pipeline is preserved; the old synthetic five-feature model is not used. |
| Original Compose, Prometheus and Docker files | Root `docker-compose.yml`, `prometheus.yml`, and FraudPulse Dockerfiles | Services are consolidated without maintaining two conflicting model services. |

The original `test_batch.csv` and screenshots are not imported: the CSV follows the incompatible old schema and the repository's content has no verified redistribution license. The imported RiskForge frontend and test suite remain available under `riskforge/frontend/` and `riskforge/tests/`.

## Dependency-lockfile note

The original engine's `rust-detector/Cargo.lock` is not copied. Its manifest uses `reqwest 0.11` and `tokio 1.28`, while FraudPulse uses `reqwest 0.12` and `tokio 1.38`. Reusing that lockfile would not faithfully lock the current dependency graph. A matching FraudPulse `Cargo.lock` remains a reproducibility follow-up; the CI checks currently resolve dependencies from `Cargo.toml`.
