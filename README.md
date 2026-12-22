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
