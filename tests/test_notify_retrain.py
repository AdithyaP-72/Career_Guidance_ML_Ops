"""Tests for automated retraining PR summary generation and email alerting."""

from unittest.mock import MagicMock

from scripts.notify_retrain import build_summary, send_email


def _sample_report() -> dict:
    return {
        "mode": "synthetic_2026_experiment",
        "trigger": "workflow_dispatch",
        "status": "completed",
        "decision": "eligible",
        "decision_reason": "All checks passed.",
        "run_key": "nonexistent-key",
        "completed_at": "2026-11-30T14:00:00+00:00",
        "drift": {
            "status": "critical",
            "overall_psi": 0.634,
            "sample_count": 2391,
            "top_drifted": ["ai_skills", "predicted_role"],
        },
        "champion": {
            "algorithm": "complement_nb_cal",
            "registry_version": "1",
            "metrics": {
                "synthetic_eval": {"top1": 0.54, "top3": 0.798, "macro_f1": 0.52, "ece": 0.048},
                "real_2025": {"top1": 0.565, "top3": 0.802, "macro_f1": 0.544, "ece": 0.072},
            },
        },
        "challenger": {
            "algorithm": "complement_nb_cal",
            "registry_version": "2",
            "model_size_mb": 1.96,
            "p95_latency_ms": 56.7,
            "metrics": {
                "synthetic_eval": {"top1": 0.615, "top3": 0.841, "macro_f1": 0.533, "ece": 0.080},
                "real_2025": {"top1": 0.564, "top3": 0.800, "macro_f1": 0.539, "ece": 0.077},
            },
        },
        "quality_gate": {"passed": True},
    }


def test_build_summary_includes_metrics_and_links():
    review, card_md, body = build_summary(
        _sample_report(),
        run_url="https://github.com/example/repo/actions/runs/123",
        pr_url="https://github.com/example/repo/pull/45",
    )
    assert review["decision"] == "eligible"
    assert review["drift"]["overall_psi"] == 0.634
    assert "https://github.com/example/repo/pull/45" in body
    assert "79.80%" in body and "84.10%" in body
    assert "Human Review Checklist" in body
    assert "Retraining Candidate Model Card" in card_md


def test_send_email_skips_when_smtp_unconfigured(monkeypatch):
    for var in ("SMTP_USERNAME", "SMTP_PASSWORD", "ALERT_EMAIL_TO"):
        monkeypatch.delenv(var, raising=False)
    assert send_email("Subject", "Body") is False


def test_send_email_dispatches_via_smtp(monkeypatch):
    monkeypatch.setenv("SMTP_SERVER", "smtp.example.test")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USERNAME", "bot@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "app-password")
    monkeypatch.setenv("ALERT_EMAIL_TO", "reviewer@example.test")

    smtp_instance = MagicMock()
    smtp_ctx = MagicMock()
    smtp_ctx.__enter__.return_value = smtp_instance
    monkeypatch.setattr("scripts.notify_retrain.smtplib.SMTP", lambda host, port, timeout: smtp_ctx)

    assert send_email("Review PR #45", "Please review https://github.com/example/repo/pull/45") is True
    smtp_instance.starttls.assert_called_once()
    smtp_instance.login.assert_called_once_with("bot@example.test", "app-password")
    sent = smtp_instance.send_message.call_args[0][0]
    assert sent["To"] == "reviewer@example.test"
    assert "pull/45" in sent.get_content()
