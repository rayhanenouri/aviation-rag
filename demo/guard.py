"""Input validation and usage limits for the public demo (no Streamlit or model imports, unit-tested).

The demo runs on a free LLM API key, so free-form questions are capped per visitor session and per
day for the whole Space. Guided-tour questions are capped too: they also call the LLM.
"""

import json
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

MIN_CHARS = 8
MAX_CHARS = 300
SESSION_LIMIT = 6
DAILY_LIMIT = 300


def validate_question(text: str) -> Optional[str]:
    """Return an error message, or None when the question can be sent to the pipeline."""
    text = (text or "").strip()
    if len(text) < MIN_CHARS:
        return f"Please ask a full question (at least {MIN_CHARS} characters)."
    if len(text) > MAX_CHARS:
        return f"Please keep questions under {MAX_CHARS} characters."
    return None


@dataclass
class DailyQuota:
    """Global per-day counter persisted to a small JSON file, safe across Streamlit threads."""

    path: Path
    limit: int = DAILY_LIMIT

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def _read(self, today: str) -> int:
        try:
            state = json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return 0
        return state.get("count", 0) if state.get("day") == today else 0

    def remaining(self, today: Optional[str] = None) -> int:
        today = today or date.today().isoformat()
        with self._lock:
            return max(0, self.limit - self._read(today))

    def consume(self, today: Optional[str] = None) -> bool:
        """Take one unit if available; False once the daily limit is reached."""
        today = today or date.today().isoformat()
        with self._lock:
            used = self._read(today)
            if used >= self.limit:
                return False
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"day": today, "count": used + 1}))
            return True
