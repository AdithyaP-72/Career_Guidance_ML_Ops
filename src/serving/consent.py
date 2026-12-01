"""Opt-in consented prediction store with automatic 30-day retention expiry.

Records only anonymized canonical skills (`cleaned.known`), experience years,
predicted role, confidence, model version, and UTC timestamps — never unknown
skills, raw resume files, extracted text, or client identifiers.
"""

from __future__ import annotations

import json
import os
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

RETENTION_DAYS = 30
MAX_ENTRIES = 1000


class ConsentStore:
    """Bounded in-memory (and optional JSONL) store enforcing a 30-day TTL."""

    def __init__(self, log_path: Path | None = None, retention_days: int = RETENTION_DAYS) -> None:
        self.log_path = log_path
        self.retention_days = retention_days
        self._lock = Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=MAX_ENTRIES)
        if self.log_path and self.log_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.log_path is not None
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        loaded = [json.loads(line) for line in lines if line.strip()]
        self._entries.extend(loaded[-MAX_ENTRIES:])
        self.prune()

    def record(
        self,
        *,
        known_skills: list[str],
        experience_years: float | None,
        top_role: str,
        confidence: float,
        model_version: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ts = (now or datetime.now(UTC)).astimezone(UTC)
        expires = ts + timedelta(days=self.retention_days)
        entry = {
            "recorded_at": ts.isoformat(),
            "expires_at": expires.isoformat(),
            "skills": list(known_skills),
            "experience_years": experience_years,
            "top_role": top_role,
            "confidence": confidence,
            "model_version": model_version,
        }
        with self._lock:
            removed = self._prune_locked(ts)
            self._entries.append(entry)
            if self.log_path:
                if removed:
                    self._flush_locked()
                else:
                    self._append_locked(entry)
        return entry

    def prune(self, now: datetime | None = None) -> int:
        ts = (now or datetime.now(UTC)).astimezone(UTC)
        with self._lock:
            removed = self._prune_locked(ts)
            if removed and self.log_path:
                self._flush_locked()
            return removed

    def entries(self, now: datetime | None = None) -> list[dict[str, Any]]:
        self.prune(now)
        with self._lock:
            return list(self._entries)

    def _prune_locked(self, now: datetime) -> int:
        kept = [e for e in self._entries if datetime.fromisoformat(e["expires_at"]) > now]
        removed = len(self._entries) - len(kept)
        if removed:
            self._entries = deque(kept, maxlen=MAX_ENTRIES)
        return removed

    def _write_mode(self, mode: str, text: str) -> None:
        assert self.log_path is not None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC)
        fd = os.open(self.log_path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)

    def _append_locked(self, entry: dict[str, Any]) -> None:
        self._write_mode("a", json.dumps(entry) + "\n")

    def _flush_locked(self) -> None:
        self._write_mode("w", "".join(json.dumps(e) + "\n" for e in self._entries))


def configure_consent_store() -> ConsentStore:
    """Create the ConsentStore from CONSENT_LOG_PATH when configured."""
    raw = os.environ.get("CONSENT_LOG_PATH", "").strip()
    return ConsentStore(Path(raw) if raw else None)
