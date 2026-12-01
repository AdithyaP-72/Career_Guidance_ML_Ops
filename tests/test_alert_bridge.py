"""Unit tests for the Alertmanager -> GitHub repository_dispatch webhook bridge."""

from __future__ import annotations

import json

import pytest

from scripts import alert_bridge


def test_should_dispatch_only_on_firing_target_alert():
    assert (
        alert_bridge.should_dispatch(
            {"alerts": [{"status": "resolved", "labels": {"alertname": "CareerDataDriftCritical"}}]}
        )
        is None
    )
    assert (
        alert_bridge.should_dispatch(
            {"alerts": [{"status": "firing", "labels": {"alertname": "CareerDataDriftWarning"}}]}
        )
        is None
    )
    firing = {"status": "firing", "labels": {"alertname": "CareerDataDriftCritical", "instance": "render:443"}}
    assert alert_bridge.should_dispatch({"alerts": [firing]}) == firing


def test_trigger_github_dispatch_respects_missing_token_and_cooldown(monkeypatch):
    monkeypatch.setattr(alert_bridge, "_LAST_SENT", 0.0)
    monkeypatch.delenv("GITHUB_DISPATCH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_DISPATCH_TOKEN_FILE", raising=False)
    sent, msg = alert_bridge.trigger_github_dispatch({"labels": {"instance": "api"}})
    assert sent is False and "missing" in msg

    calls = []

    class FakeResp:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=10):
        calls.append((req.full_url, json.loads(req.data.decode("utf-8")), req.headers["Authorization"]))
        return FakeResp()

    monkeypatch.setenv("GITHUB_DISPATCH_TOKEN", "ghp_test123")
    monkeypatch.setattr(alert_bridge.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(alert_bridge, "COOLDOWN", 60.0)
    t = iter([100.0, 110.0, 200.0])

    ok1, _ = alert_bridge.trigger_github_dispatch({"labels": {"instance": "render"}}, clock=lambda: next(t))
    ok2, msg2 = alert_bridge.trigger_github_dispatch({"labels": {"instance": "render"}}, clock=lambda: next(t))
    ok3, _ = alert_bridge.trigger_github_dispatch({"labels": {"instance": "render"}}, clock=lambda: next(t))

    assert ok1 is True and ok2 is False and "cooldown" in msg2 and ok3 is True
    assert len(calls) == 2
    assert calls[0][1]["event_type"] == "drift-critical"
    assert calls[0][2] == "Bearer ghp_test123"


def test_rate_limit_can_be_disabled_via_env(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.serving.app import app
    from tests.toy_bundle import make_toy_bundle

    monkeypatch.setenv("BUNDLE_DIR", str(make_toy_bundle(tmp_path / "b")))
    monkeypatch.setenv("RATE_PREDICT_PER_MIN", "1")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    with TestClient(app) as client:
        for _ in range(3):
            r = client.post("/predict", json={"skills": ["accounting", "tally", "gst", "tds", "excel"]})
            assert r.status_code == 200


@pytest.mark.parametrize(
    "allow_remote,url,ok", [(False, "https://example.com", False), (True, "https://example.com", True)]
)
def test_demo_drift_loopback_and_remote_validation(allow_remote, url, ok):
    import argparse

    from scripts.demo_drift import loopback

    if ok:
        assert loopback(url, allow_remote=allow_remote) == "https://example.com"
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            loopback(url, allow_remote=allow_remote)


def test_alert_bridge_serves_evidence_metrics(tmp_path, monkeypatch):
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import urlopen

    from scripts import alert_bridge

    (tmp_path / "retraining").mkdir()
    (tmp_path / "retraining" / "latest.json").write_text(
        json.dumps(
            {
                "decision": "hold_champion",
                "audit": [{"action": "promoted", "approved_by": "Reviewer", "at": "2026-01-01T00:00:00Z"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(alert_bridge, "EVIDENCE_DIR", tmp_path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), alert_bridge.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_address[1]}/metrics", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()

    assert 'decision="hold_champion"' in body
    assert 'action="promoted",approved_by="Reviewer"' in body


def test_alert_bridge_rejects_malformed_or_oversized_posts():
    import threading
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer

    from scripts import alert_bridge

    server = ThreadingHTTPServer(("127.0.0.1", 0), alert_bridge.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/alert", body=b"{bad", headers={"Content-Type": "application/json"})
        assert conn.getresponse().status == 400
        conn.close()

        conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/alert", body=b"", headers={"Content-Length": "not-a-number"})
        assert conn.getresponse().status == 400
        conn.close()

        conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/alert", headers={"Content-Length": "300000"})
        assert conn.getresponse().status == 413
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
