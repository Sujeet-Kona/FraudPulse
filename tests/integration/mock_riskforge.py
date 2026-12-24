"""Deterministic RiskForge HTTP stub for Docker integration tests."""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

STATE: dict[str, Any] = {
    "status": 200,
    "attempts": [],
    "scored_requests": [],
    "idempotency": {},
}
LOCK = threading.Lock()


def canonical_hash(request: dict[str, Any]) -> str:
    encoded = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"status": "ok"})
            return

        if self.path in ("/__admin/requests", "/__admin/state"):
            with LOCK:
                result = {
                    "attempts": list(STATE["attempts"]),
                    "scored_requests": list(STATE["scored_requests"]),
                    "idempotency_records": len(STATE["idempotency"]),
                }

            if self.path == "/__admin/requests":
                self._send(
                    200,
                    {"requests": [entry["request"] for entry in result["attempts"]]},
                )
            else:
                self._send(200, result)
            return

        self._send(404, {"detail": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)

        if self.path == "/__admin/status":
            try:
                payload = json.loads(raw)
                status = int(payload["status"])
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                self._send(400, {"detail": "status must be an integer"})
                return

            if status < 200 or status > 599:
                self._send(400, {"detail": "invalid HTTP status"})
                return

            with LOCK:
                STATE["status"] = status

            self._send(200, {"status": status})
            return

        if self.path != "/v1/risk/score":
            self._send(404, {"detail": "not found"})
            return

        try:
            request = json.loads(raw)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            request_hash = canonical_hash(request)
        except (ValueError, TypeError, json.JSONDecodeError):
            self._send(400, {"detail": "invalid JSON request"})
            return

        idempotency_key = self.headers.get("Idempotency-Key")
        if not idempotency_key:
            self._send(400, {"detail": "Idempotency-Key header is required"})
            return

        with LOCK:
            STATE["attempts"].append(
                {
                    "idempotency_key": idempotency_key,
                    "request_hash": request_hash,
                    "request": request,
                }
            )
            status = STATE["status"]

            if status != 200:
                response = None
                conflict = False
            else:
                existing = STATE["idempotency"].get(idempotency_key)

                if existing is not None and existing["request_hash"] != request_hash:
                    response = None
                    conflict = True
                elif existing is not None:
                    response = existing["response"]
                    conflict = False
                else:
                    response = {
                        "decision": "ALLOW",
                        "risk_probability": 0.01,
                        "model_version": "integration-stub",
                        "feature_version": "integration-stub",
                        "policy_version": "integration-stub",
                        "explanation": {},
                    }
                    STATE["idempotency"][idempotency_key] = {
                        "request_hash": request_hash,
                        "response": response,
                    }
                    STATE["scored_requests"].append(
                        {
                            "idempotency_key": idempotency_key,
                            "request_hash": request_hash,
                            "request": request,
                        }
                    )
                    conflict = False

        if status != 200:
            self._send(status, {"detail": f"mock RiskForge rejection HTTP {status}"})
        elif conflict:
            self._send(
                409,
                {"detail": "Idempotency-Key was reused with a different request"},
            )
        else:
            self._send(200, response)

    def log_message(self, _format: str, *_args: object) -> None:
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
