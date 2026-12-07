"""Unit tests for the public demo's input validation and usage limits."""

from demo.guard import MAX_CHARS, DailyQuota, validate_question


def test_validate_question_rejects_empty_short_and_long_input():
    assert validate_question("") is not None
    assert validate_question("  hi  ") is not None
    assert validate_question("x" * (MAX_CHARS + 1)) is not None
    assert validate_question("Which engines does EASA AD 2026-0161 apply to?") is None


def test_daily_quota_stops_at_limit_and_resets_next_day(tmp_path):
    quota = DailyQuota(tmp_path / "quota.json", limit=2)
    assert quota.consume("2026-12-07") and quota.consume("2026-12-07")
    assert not quota.consume("2026-12-07")
    assert quota.remaining("2026-12-07") == 0
    assert quota.remaining("2026-12-08") == 2 and quota.consume("2026-12-08")


def test_daily_quota_survives_a_corrupted_state_file(tmp_path):
    path = tmp_path / "quota.json"
    path.write_text("not json")
    assert DailyQuota(path, limit=1).consume("2026-12-07")
