import os

# Isolate test suite in shared in-memory SQLite and offline mode so tests never
# pollute local dev DB or stall on invalid/unconfigured external API keys.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ.setdefault("RAGFLOW_OFFLINE_TESTS", "1")
if os.environ.get("RAGFLOW_OFFLINE_TESTS") == "1":
    os.environ["GEMINI_API_KEY"] = ""
    os.environ.pop("GOOGLE_API_KEY", None)
