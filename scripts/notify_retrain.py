"""Build human-review artifacts for automated retraining and optionally send an email alert."""

from __future__ import annotations

import argparse
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

from src.utils import REPORTS, ROOT, get_logger, read_json, write_json

log = get_logger("phase3.notify")
DEFAULT_REPORT = REPORTS / "phase3" / "retraining" / "latest.json"
DEFAULT_REVIEW_JSON = REPORTS / "retraining_review.json"
DEFAULT_REVIEW_CARD = REPORTS / "retraining_model_card.md"


def _fmt_pct(value: float | None) -> str:
    return f"{value:.2%}" if isinstance(value, (int, float)) else "n/a"


def build_summary(report: dict, *, run_url: str = "", pr_url: str = "") -> tuple[dict, str, str]:
    """Return (review_json, model_card_md, notification_markdown)."""
    drift = report.get("drift") or {}
    champ = report.get("champion") or {}
    chal = report.get("challenger") or {}
    cm = champ.get("metrics") or {}
    bm = chal.get("metrics") or {}

    review = {
        "schema_version": 1,
        "mode": report.get("mode"),
        "trigger": report.get("trigger"),
        "status": report.get("status"),
        "decision": report.get("decision"),
        "decision_reason": report.get("decision_reason"),
        "run_key": report.get("run_key"),
        "completed_at": report.get("completed_at") or report.get("updated_at"),
        "drift": {
            "status": drift.get("status"),
            "overall_psi": drift.get("overall_psi"),
            "sample_count": drift.get("sample_count"),
            "top_drifted": drift.get("top_drifted", [])[:5],
        },
        "champion": {
            "algorithm": champ.get("algorithm"),
            "registry_version": champ.get("registry_version"),
            "metrics": {s: {k: m.get(k) for k in ("top1", "top3", "macro_f1", "ece")} for s, m in cm.items()},
        },
        "challenger": {
            "algorithm": chal.get("algorithm"),
            "registry_version": chal.get("registry_version"),
            "model_size_mb": chal.get("model_size_mb"),
            "p95_latency_ms": chal.get("p95_latency_ms"),
            "metrics": {s: {k: m.get(k) for k in ("top1", "top3", "macro_f1", "ece")} for s, m in bm.items()},
        },
        "quality_gate_passed": (report.get("quality_gate") or {}).get("passed"),
        "workflow_run_url": run_url or None,
    }

    lines = [
        f"## Automated Retraining Review (`{report.get('decision', 'unknown')}`)",
        "",
        f"- **Trigger:** `{report.get('trigger', 'unknown')}` | **Mode:** `{report.get('mode', 'unknown')}`",
        f"- **Drift check:** `{drift.get('status', 'n/a')}` (PSI `{drift.get('overall_psi')}`, "
        f"samples `{drift.get('sample_count')}`)",
        f"- **Decision:** `{report.get('decision', 'unknown')}` — {report.get('decision_reason', 'n/a')}",
    ]
    if run_url:
        lines.append(f"- **Workflow run:** {run_url}")
    if pr_url:
        lines.append(f"- **Pull Request:** {pr_url}")

    lines.extend(["", "| Split | Champion Top-3 | Challenger Top-3 | Challenger ECE |", "|---|---:|---:|---:|"])
    for split in ("synthetic_eval", "synthetic_holdout", "real_2025", "real_2025_eval", "real_2025_holdout"):
        if split in cm or split in bm:
            c_top3 = _fmt_pct((cm.get(split) or {}).get("top3"))
            b_top3 = _fmt_pct((bm.get(split) or {}).get("top3"))
            b_ece = (bm.get(split) or {}).get("ece")
            ece_str = f"{b_ece:.4f}" if isinstance(b_ece, (int, float)) else "n/a"
            lines.append(f"| `{split}` | {c_top3} | {b_top3} | {ece_str} |")

    lines.extend(
        [
            "",
            "### Human Review Checklist",
            "- [ ] Review drift metrics, quality gate, and challenger vs. champion trade-offs.",
            "- [ ] If satisfied, approve and merge this PR, then promote explicitly:",
            '  - Local lab: `scripts/phase3_lab.sh promote "<Reviewer Name>"`',
            "  - Production (DagsHub + Render): register/promote `@champion` and run `Actions -> CD`.",
        ]
    )
    body = "\n".join(lines) + "\n"

    run_key = report.get("run_key")
    card_src = (
        ROOT / "reports" / "phase3" / "retraining" / "runs" / run_key / "evidence" / "model_card.md"
        if run_key
        else None
    )
    card_md = (
        card_src.read_text(encoding="utf-8")
        if card_src and card_src.is_file()
        else f"# Retraining Candidate Model Card\n\n{body}"
    )
    return review, card_md, body


def send_email(subject: str, body: str) -> bool:
    """Send an SMTP email notification if SMTP secrets are configured; skip gracefully otherwise."""
    host = os.environ.get("SMTP_SERVER", "smtp.gmail.com").strip()
    port = int(os.environ.get("SMTP_PORT", "587"))
    username = os.environ.get("SMTP_USERNAME", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "").strip()
    recipient = os.environ.get("ALERT_EMAIL_TO", "").strip()
    sender = os.environ.get("SMTP_FROM", username).strip()

    if not (username and password and recipient):
        log.info("Skipping email alert: SMTP_USERNAME, SMTP_PASSWORD, or ALERT_EMAIL_TO not configured.")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(body)

    context = ssl.create_default_context()
    with smtplib.SMTP(host, port, timeout=30) as server:
        server.starttls(context=context)
        server.login(username, password)
        server.send_message(msg)
    log.info("Review email sent to configured recipient.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--review-json", type=Path, default=DEFAULT_REVIEW_JSON)
    parser.add_argument("--review-card", type=Path, default=DEFAULT_REVIEW_CARD)
    parser.add_argument("--pr-body-out", type=Path)
    parser.add_argument("--run-url", default="")
    parser.add_argument("--pr-url", default="")
    parser.add_argument("--send-email", action="store_true")
    args = parser.parse_args()

    if not args.report.is_file():
        raise SystemExit(f"Retraining report not found: {args.report}")
    report = read_json(args.report)
    review, card_md, body = build_summary(report, run_url=args.run_url, pr_url=args.pr_url)

    args.review_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(review, args.review_json)
    args.review_card.parent.mkdir(parents=True, exist_ok=True)
    args.review_card.write_text(card_md, encoding="utf-8", newline="\n")
    if args.pr_body_out:
        args.pr_body_out.parent.mkdir(parents=True, exist_ok=True)
        args.pr_body_out.write_text(body, encoding="utf-8", newline="\n")

    if args.send_email:
        decision = report.get("decision", "completed")
        subject = f"[CareerCompass MLOps] Auto-Retrain Ready for Human Review ({decision})"
        send_email(subject, body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
