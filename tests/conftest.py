import pytest
from fastapi.testclient import TestClient

from monitor_server.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The server with a fresh, empty database for each test."""
    monkeypatch.setenv("MONITOR_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.delenv("MONITOR_API_KEY", raising=False)
    monkeypatch.setenv("MONITOR_CHECK_SECONDS", "0")  # tests run the alert checks themselves
    with TestClient(app) as c:
        yield c
