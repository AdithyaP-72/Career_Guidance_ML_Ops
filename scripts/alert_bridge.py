"""Lightweight Alertmanager -> GitHub Actions repository_dispatch webhook bridge.

Listens on 0.0.0.0:9095 inside the Compose stack. When Prometheus Alertmanager sends
a firing CareerDataDriftCritical webhook, debounces within ALERT_COOLDOWN_SECONDS
and triggers `drift-critical` repository_dispatch so drift_retrain.yml starts automatically.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.serving.phase3_evidence import evidence_metrics  # noqa: E402

ALERT_NAME = os.environ.get("TARGET_ALERT", "CareerDataDriftCritical")
COOLDOWN = float(os.environ.get("ALERT_COOLDOWN_SECONDS", "300"))
PORT = int(os.environ.get("BRIDGE_PORT", "9095"))
REPO = os.environ.get("GITHUB_REPO", "AdithyaP-72/Career_Guidance_ML_Ops")
EVIDENCE_DIR = Path(os.environ.get("PHASE3_EVIDENCE_DIR", "/app/reports/phase3"))

_LOCK = threading.Lock()
_LAST_SENT = 0.0


def load_token() -> str:
    path = os.environ.get("GITHUB_DISPATCH_TOKEN_FILE", "")
    if path and Path(path).is_file():
        return Path(path).read_text(encoding="utf-8").strip()
    return os.environ.get("GITHUB_DISPATCH_TOKEN", "").strip()


def should_dispatch(payload: dict) -> dict | None:
    alerts = payload.get("alerts") or []
    firing = [a for a in alerts if a.get("status") == "firing" and a.get("labels", {}).get("alertname") == ALERT_NAME]
    return firing[0] if firing else None


def trigger_github_dispatch(alert: dict, *, clock=time.monotonic) -> tuple[bool, str]:
    global _LAST_SENT
    token = load_token()
    if not token:
        return False, "skipped: missing GITHUB_DISPATCH_TOKEN"
    now = clock()
    with _LOCK:
        if _LAST_SENT and (now - _LAST_SENT) < COOLDOWN:
            return False, "skipped: cooldown active"
        _LAST_SENT = now
    body = json.dumps(
        {
            "event_type": "drift-critical",
            "client_payload": {
                "alertname": ALERT_NAME,
                "instance": alert.get("labels", {}).get("instance", ""),
                "summary": alert.get("annotations", {}).get("summary", ""),
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/dispatches",
        data=body,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return True, f"dispatched (HTTP {resp.status})"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self._reply(200, {"status": "ok"})
        elif self.path == "/metrics":
            encoded = evidence_metrics(EVIDENCE_DIR).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/alert":
            self._reply(404, {"error": "not found"})
            return
        raw_len = self.headers.get("Content-Length", "0").strip()
        if not raw_len.isdigit():
            self._reply(400, {"error": "invalid content-length"})
            return
        length = int(raw_len)
        if length > 256_000:
            self._reply(413, {"error": "payload too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._reply(400, {"error": "invalid json"})
            return
        if not isinstance(payload, dict):
            self._reply(400, {"error": "expected json object"})
            return
        alert = should_dispatch(payload)
        if not alert:
            self._reply(200, {"action": "ignored"})
            return
        try:
            sent, msg = trigger_github_dispatch(alert)
            print(f"[alert-bridge] {msg}", flush=True)
            self._reply(200, {"action": "dispatched" if sent else "skipped", "detail": msg})
        except urllib.error.URLError as exc:
            print(f"[alert-bridge] dispatch error: {exc}", flush=True)
            self._reply(502, {"action": "error"})

    def _reply(self, code: int, body: dict) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args) -> None:
        return


def main() -> None:
    print(f"[alert-bridge] listening on :{PORT} -> repo {REPO}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
