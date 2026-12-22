"""Deterministic RiskForge HTTP stub used only by the Docker integration smoke test."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

STATE: dict[str, Any] = {"status": 200, "requests": []}
LOCK = threading.Lock()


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
        if self.path == "/__admin/requests":
            with LOCK:
                requests = list(STATE["requests"])
            self._send(200, {"requests": requests})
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
        except json.JSONDecodeError:
            self._send(400, {"detail": "invalid JSON"})
            return

        with LOCK:
            STATE["requests"].append(request)
            status = STATE["status"]

        if status != 200:
            self._send(status, {"detail": f"mock RiskForge rejection HTTP {status}"})
            return

        self._send(
            200,
            {
                "decision": "ALLOW",
                "risk_probability": 0.01,
                "model_version": "integration-stub",
                "feature_version": "integration-stub",
                "policy_version": "integration-stub",
                "explanation": {},
            },
        )

    def log_message(self, _format: str, *_args: object) -> None:
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
