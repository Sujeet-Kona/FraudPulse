# Security review and deployment boundary

**Status:** source-level review only. This document does not represent a penetration test, threat-model sign-off, or production security certification.

## Current controls

- RiskForge loads the serving artifact from disk and validates its schema and guarded library versions. FraudPulse's container startup also checks the pinned SHA-256 before running migrations or Uvicorn.
- Reviewer endpoints require `X-Reviewer-API-Key`. The configured key is compared with `hmac.compare_digest`; reviewer operations return 503 when reviewer credentials are not configured and 401 for a missing or incorrect key.
- Database connection errors are not returned with connection strings. RiskForge's artifact errors expose fixed client-facing messages while detailed causes are logged server-side.
- The Rust detector validates the versioned event envelope, rejects unknown fields and bounds transaction IDs, history size and error-response details.
- Secrets and the model artifact are excluded from the repository; `.env.example` contains placeholders, not production credentials.

## Important limitations

The current Compose stack is a local development/demo environment, **not safe for direct public or shared-network exposure**:

- The scoring endpoint `POST /v1/risk/score` does not require authentication.
- Reviewer access uses one shared API key and one configured reviewer identity; there is no user/role management, key rotation workflow or per-user audit identity.
- The primary Compose file now binds published service ports to `127.0.0.1`, limiting host-published access to the local machine. This is a local-development safeguard, not service authentication or a substitute for network policy. Redis and Redpanda still have no authentication/TLS; Grafana and PostgreSQL use development fallback credentials unless overridden.
- The stack does not configure TLS termination, a production ingress, request rate limiting, network policy or centralized secret management.
- The Rust DLQ stores the original transaction payload as hex. Redis history and request snapshots also contain transaction data. Treat broker topics, Redis, logs and DLQ retention as sensitive.
- Metrics endpoints are unauthenticated and expose operational metadata.

## Required safeguards before any shared deployment

1. Keep the primary Compose stack on loopback for local use. For any shared deployment, put services behind a private network and authenticated TLS ingress; do not publish Redis, Kafka, PostgreSQL or detector metrics publicly.
2. Add authentication and authorization to the scoring API, and use per-user or service identities with rotation for reviewer operations.
3. Remove development credential fallbacks; inject unique secrets through a secret manager.
4. Configure network restrictions, rate limits, request/body limits and explicit CORS policy at the ingress/API boundary.
5. Define retention and access controls for Kafka topics, Redis, DLQ records, audit data and logs. Avoid production cardholder data in this prototype.
6. Review logging and error payloads for sensitive values; ensure DLQ access is restricted and retention is bounded.
7. Run dependency, container-image, infrastructure and application security scans, then perform a deployment-specific threat model and penetration test.

Until these items are implemented and verified, run FraudPulse only with synthetic or otherwise approved test data in a local, access-controlled environment.
