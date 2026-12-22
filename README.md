# FraudPulse

FraudPulse is an engineering project exploring real-time fraud decisioning by combining a streaming transaction pipeline with RiskForge's frozen, explainable ML scoring workflow.

> **Status: integration foundation implemented; end-to-end verification pending.** The Rust detector and Python contract validator are in place, but this branch is not yet deployment-ready.

## Architecture

- **Redpanda / Kafka** — transaction event transport
- **Rust detector** — stream consumption, point-in-time history lookup and orchestration
- **Redis** — 24-hour transaction-history state
- **RiskForge FastAPI** — model inference, calibrated probability, ALLOW / REVIEW / BLOCK policy and TreeSHAP explanations
- **PostgreSQL** — RiskForge audit persistence
- **Prometheus + Grafana** — metrics and monitoring
- **Docker Compose** — local service orchestration

The reference engine's architecture is used as a design reference; its source code is not copied. The inspected reference repository had no verifiable LICENSE file in its GitHub tree, so source redistribution is intentionally avoided.

RiskForge is pinned to commit `86a6510219bae7b9b3ea2782c7a14f99243ec8c8` by `Dockerfile.riskforge`. The serving artifact is not committed; its expected SHA-256 is pinned in Compose and verified before the API starts.

## Event contract

Input Kafka values must use this JSON envelope:

```json
{
  "schema_version": "riskforge-transaction-v1",
  "transaction": {
    "TransactionID": "txn-000001",
    "TransactionDT": 1700000000,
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

`TransactionDT` uses RiskForge's elapsed-seconds time scale, not an ISO timestamp or Unix epoch. The transaction event must contain real source values. FraudPulse rejects unknown or malformed fields and does not invent missing model inputs.

## Processing flow

1. The Rust detector consumes `raw-transactions`.
2. It validates the versioned event contract.
3. It loads the preceding 24 hours from Redis sorted sets keyed by card and address, excludes the current timestamp, and deduplicates by transaction ID.
4. It sends the current transaction and prior history to RiskForge `POST /v1/risk/score`.
5. It persists the scored transaction into Redis history using idempotent sorted-set writes. The strict timestamp bound prevents a retry from seeing the current event as its own history.
6. It publishes the original event plus the complete RiskForge response under `risk_assessment` to `processed-transactions`, then commits the Kafka offset. Malformed JSON, contract-invalid events, and RiskForge HTTP 4xx request rejections are published to `fraudpulse-dead-letter` with source topic/partition/offset, a reason, and the original bytes hex-encoded; the input offset is committed only after the DLQ publish succeeds. RiskForge 5xx responses and transport failures remain uncommitted for retry.

RiskForge remains responsible for its exact feature builder, calibrated probability, policy and explanation. Inference failures do not produce a fabricated ALLOW decision or commit the consumed Kafka message. A stable `Idempotency-Key` is sent for retry-safe scoring. If output publication succeeds but the input-offset commit fails, Kafka may redeliver the event and the output may be duplicated; downstream consumers should deduplicate using the transaction key. FraudPulse does not claim exactly-once delivery.

## Local setup

1. Place the locally generated artifact at `artifacts/serving/riskforge_serving_artifact.joblib`. The path is Git-ignored and mounted read-only into the RiskForge container.
2. Set non-default credentials in a local `.env` file before running the stack.
3. Start services with `docker compose up --build`.
4. Publish valid events to Kafka topic `raw-transactions`.
5. Read results from `processed-transactions`.

Endpoints:
- RiskForge API docs: `http://localhost:8000/docs`
- Detector Prometheus metrics: `http://localhost:8001/metrics`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

The reference generator emits a different synthetic schema and must not be used as a source of RiskForge model inputs.

## Verification status

The dependency-free Python contract tests, Rust `cargo check`, Rust unit tests, and Docker Compose configuration validation passed in GitHub Actions on the reliability-hardening commit.

The following have **not** yet been verified: Docker image builds, Compose startup, artifact loading and hash validation in-container, database migrations, live RiskForge inference parity, Redis time-window behavior against a running Redis instance, and end-to-end Kafka processing. Do not treat the project as deployment-ready until these checks pass.

See [docs/transaction-contract.md](docs/transaction-contract.md) for the detailed event contract and implementation notes.
