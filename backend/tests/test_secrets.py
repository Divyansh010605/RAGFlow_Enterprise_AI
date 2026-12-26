import logging
from pathlib import Path
import sys
import pytest
from app.config import SecretRedactingFilter, Settings, validate_startup_secrets

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_env import generate_env_content


def test_settings_uses_secret_str_masking():
    s = Settings(jwt_secret="super-secret-value-that-is-at-least-32-chars", gemini_api_key="AIzaFakeKey1234567890")
    rendered = repr(s)
    assert "super-secret-value" not in rendered
    assert "AIzaFakeKey1234567890" not in rendered
    assert "**********" in rendered


def test_startup_refuses_weak_or_placeholder_jwt_secret(monkeypatch):
    monkeypatch.delenv("RAGFLOW_OFFLINE_TESTS", raising=False)
    for weak in ("", "short", "development-secret-change-me", "change-me-before-deployment"):
        with pytest.raises(RuntimeError):
            validate_startup_secrets(jwt_secret=weak, app_env="production")

    # Strong >= 32-char secret passes
    validate_startup_secrets(jwt_secret="x" * 40, app_env="production")


def test_log_redacting_filter_masks_tokens():
    flt = SecretRedactingFilter()
    rec = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Auth header Bearer eyJhbGciOiJIUzI1NiJ9.abc.def and key AIzaSyD12345678901234567890",
        args=(),
        exc_info=None,
    )
    assert flt.filter(rec) is True
    assert "eyJhbGciOiJIUzI1NiJ9" not in rec.msg
    assert "AIzaSyD" not in rec.msg
    assert "[REDACTED]" in rec.msg


def test_generate_env_produces_unique_strong_secrets():
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    out1 = generate_env_content(template)
    out2 = generate_env_content(template)
    assert out1 != out2
    assert "ragflow_dev_password" not in out1
    assert "change-me-before-deployment" not in out1
    for line in out1.splitlines():
        if line.startswith("JWT_SECRET="):
            assert len(line.split("=", 1)[1]) >= 40
