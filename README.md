# FraudPulse

FraudPulse is a streaming fraud-risk engineering project that combines a Kafka-compatible event pipeline with the complete RiskForge research and inference codebase.

> **Status: integrated engineering prototype; real-model acceptance pending.** The full RiskForge source snapshot has been imported and the streaming integration has passed the current GitHub CI suite, including Docker image builds and a Redpanda/Redis contract smoke test using a deterministic RiskForge HTTP stub. The real serving artifact, real-model inference, offline/API parity and full local Compose acceptance have not been verified. This is not a production-readiness claim.

## Architecture

```mermaid
flowchart LR
  GEN[Optional synthetic generator] --> RAW[(Redpanda: raw-transactions)]
  RAW --> DET[Rust detector]
  DET <--> REDIS[(Redis: 24h point-in-time history)]
  DET --> API[RiskForge FastAPI]
  API <--> DB[(PostgreSQL audit and review)]
  DET --> OUT[(processed-transactions)]
  DET --> DLQ[(fraudpulse-dead-letter)]
  OUT --> OBS[Optional stream observer]
  DLQ --> OBS
  DET --> PROM[Prometheus]
  PROM --> GRAF[Grafana]
  API --> UI[RiskForge React review console]
```

- **Redpanda / Kafka** transports versioned transaction events.
- **Rust detector** validates events, loads point-in-time history, calls RiskForge, and publishes scored output.
- **Redis** stores 24-hour card/address history.
- **RiskForge FastAPI** owns the 28-feature builder, frozen model, calibration, decision policy, explanations, audit API and human-review API.
- **PostgreSQL** stores RiskForge audit decisions, idempotency records and review workflow state.
- **RiskForge React frontend** provides the review interface.
- **Prometheus + Grafana** provide detector telemetry and monitoring; the Prometheus datasource and FraudPulse overview dashboard are provisioned automatically.
- **Optional demo tools** publish synthetic contract-valid events and observe processed/dead-letter topics.

The original real-time fraud engine was inspected as an architectural reference. Its repository had no verified LICENSE file at the inspected commit, so its source code was not copied. The old generator, detector and ML service used a different transaction schema and model contract. FraudPulse uses independently implemented equivalents where useful and retains RiskForge as the only model-serving implementation.

## Preserved source code

The complete tracked RiskForge source snapshot is stored under `riskforge/`:

- Upstream: [Sujeet-Kona/RiskForge](https://github.com/Sujeet-Kona/RiskForge)
- Imported commit: `86a6510219bae7b9b3ea2782c7a14f99243ec8c8`
- Imported tracked files: **156**
- Includes the API, model and feature pipeline, calibration, policy, explainability, tracking, scripts, reports, Alembic migrations, React frontend, tests, docs and configuration.

The snapshot is kept under its own directory to avoid overwriting FraudPulse's existing root-level Docker, Rust, contract and CI files. The integration manifest is in [docs/INTEGRATION_MANIFEST.md](docs/INTEGRATION_MANIFEST.md).

## Event contract

Input Kafka values use this JSON envelope:

```json
{
  "schema_version": "riskforge-transaction-v1",
  "transaction": {
    "TransactionID": "txn-000001",
    "TransactionDT": 1000000,
    "TransactionAmt": 125.50,
    "card1": 123456,
    "addr1": 315,
    "addr2": 87,
    "ProductCD": "W",
    "card6": "debit",
    "P_emaildomain": "gmail.com",
    "R_emaildomain": "gmail.com",
    "C1": 1,
    "C2": 1,
    "C11": 2,
    "C13": 1,
    "D2": null,
    "D3": null,
    "D4": null,
    "D8": null,
    "D10": null,
    "D11": null,
    "D15": null
  }
}
```

`TransactionDT` is a non-negative integer of elapsed seconds on the same relative time scale used by RiskForge's offline IEEE-CIS feature pipeline; it is not Unix time or an ISO timestamp. The demo generator starts at `GENERATOR_START_DT` (default `1000000`) and increments this elapsed-time value per event. When restarting it against existing Redis history, set `GENERATOR_START_DT` above the last emitted value; do not reset the clock while retaining old history. Transaction IDs must be non-empty and fit RiskForge's request constraints. Unknown fields and malformed values are rejected rather than silently mapped.

## Processing flow

1. The Rust detector consumes `raw-transactions`, which Compose creates with exactly one partition. The detector refuses to start if the topic has a different partition count and uses a Redis-backed watermark to dead-letter newly arriving events older than the last successfully scored `TransactionDT`. Equal timestamps are allowed; retries with a persisted request snapshot bypass the late-event check.
2. It validates the versioned event contract.
3. It loads the preceding 24 hours from Redis sorted sets keyed by card and address, excludes the current timestamp, and deduplicates by transaction ID.
4. It sends the current transaction and prior history to RiskForge `POST /v1/risk/score`.
5. RiskForge builds its existing features, scores with the frozen model, calibrates the probability, applies the locked policy and returns explanations and version identifiers.
6. The detector persists the transaction into Redis history and publishes the original event plus the RiskForge response under `risk_assessment` to `processed-transactions`.
7. Malformed JSON and contract-invalid events are published to `fraudpulse-dead-letter` with source metadata and the original bytes encoded as hex.

RiskForge remains authoritative for feature engineering, calibration, policy and explanations. FraudPulse does not train a substitute model or turn inference failures into a fabricated ALLOW decision. A Redis request snapshot pins the exact transaction-plus-history body across retries, so RiskForge idempotency keys are not reused with newly assembled history. The snapshot is retained for up to seven days and removed after a successful output publish and offset commit. Permanent RiskForge 4xx responses are dead-lettered; 408, 425, 429 and 5xx responses remain retryable. Prior history above RiskForge's 2,000-row request limit is dead-lettered rather than truncated. Kafka may redeliver if output publication succeeds but offset commit fails; downstream consumers should deduplicate using the transaction key. FraudPulse does not claim exactly-once delivery.

## Local setup

1. Copy `.env.example` to `.env` and change the local database/Grafana passwords.
2. Install the local serving artifact with `python scripts/install_riskforge_artifact.py /path/to/riskforge_serving_artifact.joblib`. The script verifies the pinned SHA-256 and refuses to overwrite a different existing artifact.
3. Start the core stack:

   ```bash
   docker compose up --build
   ```

4. Publish events to Kafka topic `raw-transactions`, then read `processed-transactions`.

### Optional synthetic demo

The generator and observer are opt-in, so they do not start during a normal Compose run:

```bash
docker compose --profile demo up --build
```

The generator publishes contract-valid synthetic transactions to the single-partition `raw-transactions` topic using a fixed Kafka key; the observer prints scored decisions and dead-letter messages. The synthetic anomaly rate is only a demo input distribution. It is **not** a ground-truth fraud label, model evaluation, or evidence of live fraud-detection accuracy.

For CSV ingestion, install the stream-tools dependency and publish a file whose headers use the RiskForge v1 transaction field names:

```bash
python -m pip install -r stream-tools/requirements.txt
KAFKA_BROKER=localhost:19092 python stream-tools/publish_csv.py examples/sample_transactions.csv
# Replace the sample path with your own contract-valid CSV when ready
```

CSV input is limited to 10 MiB, validated against the same contract as live events, requires non-decreasing `TransactionDT` values, and is published in file order. The legacy engine's `transaction_id,user_id,amount,location` CSV schema is intentionally rejected because it cannot be scored by RiskForge without inventing a feature mapping.

You can configure `TRANSACTIONS_PER_SECOND`, `SYNTHETIC_ANOMALY_RATE`, `TRANSACTION_COUNT`, `GENERATOR_SEED` and `GENERATOR_START_DT` in `.env`. `GENERATOR_START_DT` is an elapsed-seconds offset, not a wall-clock timestamp; increase it before restarting the generator if the Redis history volume is retained.

### Endpoints

- RiskForge review dashboard: `http://localhost:8080`
- RiskForge API docs: `http://localhost:8000/docs`
- Detector Prometheus metrics: `http://localhost:8001/metrics`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

## Model artifact

The serving artifact is intentionally not committed. The artifact supplied for this review was independently checked and its SHA-256 matched the expected value below. This verifies file identity only; it does not establish successful model deserialization, inference, or end-to-end Compose acceptance. Compose mounts the locally supplied artifact read-only and passes the expected SHA-256:

`b6dd06fd9b5770e74ab1f02415a93c74ba2cbb3b7c4ab97aa3f66123959f77ca`

The RiskForge container refuses to start if the artifact is absent or its hash differs. The Dockerfile now builds from the imported local `riskforge/` snapshot; it no longer downloads RiskForge source from GitHub at image-build time.

## CI and verification

- The original FraudPulse CI validates the event contract, lints the Python integration tools, checks Rust, validates Compose and builds all service images.
- Its integration-smoke job starts real Redpanda and Redis with a deterministic RiskForge HTTP stub, then checks processed output, point-in-time Redis history and permanent-422 dead-lettering.
- `.github/workflows/riskforge-ci.yml` adds the imported RiskForge backend tests, PostgreSQL migrations, frontend unit tests/build and browser review E2E.
- The new generator tests validate the event schema and timestamp behavior.
- On application-code head `c3ab022c8eb6c3f57390d8bb2dea62af8e2f09f7` (followed by this README-only verification update), both PR workflows passed: FraudPulse CI run [51512798947](https://github.com/Sujeet-Kona/FraudPulse/actions/runs/51512798947) and RiskForge integrated CI run [51512798859](https://github.com/Sujeet-Kona/FraudPulse/actions/runs/51512798859). The PR checks include locked Rust checks/tests using the committed `rust-detector/Cargo.lock`, all FraudPulse service image builds, the Redpanda/Redis contract smoke with a deterministic RiskForge HTTP stub, RiskForge backend tests/migrations, frontend tests/build and browser review E2E. The matching push-triggered RiskForge workflow [51512791841](https://github.com/Sujeet-Kona/FraudPulse/actions/runs/51512791841) passed. The push-triggered FraudPulse workflow [51512791810](https://github.com/Sujeet-Kona/FraudPulse/actions/runs/51512791810) has completed its contract, Compose, Rust and integration jobs; its image-build job was still finishing cleanup when this README update was prepared.

The primary Compose file binds published service ports to `127.0.0.1` for local-only host access. This does not add service authentication or TLS; see [docs/SECURITY.md](docs/SECURITY.md).

Passing CI is necessary but not sufficient. The stubbed integration test does not validate the actual RiskForge model artifact. Full Compose startup with the authorized artifact, real RiskForge inference and offline/API parity must still be verified before deployment readiness is claimed.

See [docs/transaction-contract.md](docs/transaction-contract.md), [docs/INTEGRATION_MANIFEST.md](docs/INTEGRATION_MANIFEST.md), [docs/ML_VALIDATION_REPORT.md](docs/ML_VALIDATION_REPORT.md), [docs/RELIABILITY_AND_FAILURE_MODES.md](docs/RELIABILITY_AND_FAILURE_MODES.md), [docs/SECURITY.md](docs/SECURITY.md), [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) and [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md) for implementation details, evaluation evidence, known limits and deployment boundaries.
