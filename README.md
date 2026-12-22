# FraudPulse

FraudPulse is an engineering project exploring real-time fraud decisioning by combining a streaming transaction pipeline with RiskForge's frozen, explainable ML scoring workflow.

> **Current status: integration in progress.** The repository is being built in small, reviewable steps. No end-to-end runtime verification is claimed yet.

## Intended architecture

The existing service boundaries are intended to remain:

- **Redpanda / Kafka** — transaction event transport
- **Rust detector** — stream consumption and orchestration
- **Redis** — transaction-history state
- **FastAPI** — model inference and decision API
- **Streamlit** — operations interface
- **Prometheus + Grafana** — metrics and monitoring
- **Docker Compose** — local service orchestration

The ML integration is planned around RiskForge's locked 28-feature contract, chronological behavioral features, calibrated probabilities, ALLOW / REVIEW / BLOCK policy, and feature-level explanations.

## Important integration constraints

The original stream's current event payload does not contain the fields or strictly-prior history required by RiskForge. The integration must add and validate that contract rather than fabricate missing model inputs.

The RiskForge serving artifact and IEEE-CIS source data are not committed to the RiskForge repository. FraudPulse will not invent a replacement model or silently fall back to the original five-feature model. A compatible frozen artifact is required for genuine RiskForge inference.

The source repository used as an architectural reference currently has no verifiable LICENSE file in its inspected GitHub tree, despite an MIT statement in its README. No source code from that repository is being redistributed in this repository pending license clarification or permission.

## Development principles

1. Preserve the service architecture and change only the contracts required for compatibility.
2. Keep the RiskForge feature builder, artifact, calibration, policy and explanation path authoritative.
3. Reject invalid or incomplete model inputs instead of manufacturing confident-looking scores.
4. Add regression tests before changing existing behavior.
5. Keep each logical change in a separate commit.
6. Report test and container results only after they have actually run.

## Integration review

See [the source audit and integration blockers](docs/integration-audit.md) for inspected revisions, compatibility findings, known defects and the proposed implementation sequence.

## Verification

No end-to-end Kafka, Redis, FastAPI or Docker Compose verification is claimed at this stage.

## Implemented integration foundation

The first code step adds a dependency-free Python validator for the
`riskforge-transaction-v1` envelope at `services/riskforge_contract.py`.
It rejects unknown fields, missing identifiers, invalid timestamps, negative
amounts and non-finite numeric values. Optional RiskForge inputs remain absent
or null; the validator does not invent feature values.

Focused unit tests are in `tests/test_riskforge_contract.py`. These tests have
been added to the repository but have **not yet been executed in a project
runtime**. This is contract validation only: it does not load the uploaded
serving artifact, build behavioral features, call inference, or connect Redis
and Kafka.

## Combined FraudPulse architecture

FraudPulse combines the real-time streaming architecture pattern of
[realtime-fraud-detection-engine](https://github.com/jbhavya876/realtime-fraud-detection-engine)
with the owned, frozen inference implementation in
[RiskForge](https://github.com/Sujeet-Kona/RiskForge).

The reference engine's architecture is used as a design reference; its source
code is not copied. RiskForge is pinned to commit
`86a6510219bae7b9b3ea2782c7a14f99243ec8c8` by `Dockerfile.riskforge`.

~~~mermaid
flowchart LR
  Producer[Transaction producer] --> RP[Redpanda raw-transactions]
  RP --> Detector[Rust stream detector]
  Detector <--> Redis[(Redis point-in-time history)]
  Detector --> API[RiskForge FastAPI]
  API --> Model[28-feature XGBoost + isotonic calibration]
  API --> Policy[policy-001]
  API --> Explain[TreeSHAP reason codes]
  API --> Audit[(RiskForge PostgreSQL audit)]
  API --> Detector
  Detector --> Out[Redpanda processed-transactions]
~~~

### Event contract

The input Kafka value is a JSON envelope:

~~~json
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
~~~

`TransactionDT` must use the RiskForge elapsed-seconds time scale, not an ISO
timestamp or Unix epoch. The transaction event must contain the real source
values required by RiskForge. FraudPulse does not invent missing categorical
or C/D values.

The Rust detector loads the preceding 24 hours from Redis sorted sets keyed by
card and address, excludes the current timestamp with an exclusive upper bound,
deduplicates history by transaction ID, and sends the current transaction plus
history to `POST /v1/risk/score`. RiskForge remains responsible for the exact
28-feature builder, calibrated probability, policy and explanation. The
detector publishes the complete RiskForge response inside `risk_assessment`
on `processed-transactions`.

A scoring failure is fail-closed: the detector does not publish a fabricated
ALLOW result or commit the consumed Kafka message. A stable
`Idempotency-Key` is sent to RiskForge so a retried event can reuse the
audited score.

### Local setup

1. Copy the locally generated RiskForge artifact into
   `artifacts/serving/riskforge_serving_artifact.joblib`. The file is ignored
   by Git and is mounted read-only into the RiskForge container.
2. Start the stack with `docker compose up --build`.
3. Publish only events matching the envelope above to Kafka topic
   `raw-transactions`.
4. Read scored events from `processed-transactions`; RiskForge API docs are
   available at `http://localhost:8000/docs`.

The included original reference generator emits a different synthetic schema
and is not compatible with this contract. It must not be used as a source of
RiskForge model inputs.

### Verification status

The Rust detector, Dockerfiles and Compose topology have been added to the
integration branch. They have **not yet been built or executed** in this
environment. The uploaded joblib file is not part of the Git repository, and
its runtime compatibility has not yet been verified. Do not treat this branch
as deployment-ready until the Rust build, artifact startup, migrations, API
parity, Redis time-window tests and end-to-end Kafka flow pass.

### Monitoring

The Rust detector exposes Prometheus metrics on port `8001`. The Compose stack
includes Prometheus at `http://localhost:9090` and Grafana at
`http://localhost:3000`. The detector exports consumed/scored transaction
counters, decision-band counters and end-to-end processing latency.
