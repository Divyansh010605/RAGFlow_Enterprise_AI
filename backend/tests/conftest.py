import os

# Isolate test suite in shared in-memory SQLite so tests never pollute local dev DB
# and run reliably even in read-only environments.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
