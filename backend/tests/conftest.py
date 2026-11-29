"""Integration test wiring against an embedded, rootless PostgreSQL."""
import os

# Point the application at the local socket-based Postgres before importing its modules.
_SOCKET = "/tmp/pgrun"
os.environ.setdefault("DATABASE_URL", f"postgresql://wangxu@/wangxu?host={_SOCKET}")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("PROJECT_ID", "wangxu-test")
os.environ.setdefault("JWT_SECRET", "test-secret-key-at-least-32-characters-long")
os.environ["SEED_DEMO"] = "false"

import pytest
from fastapi.testclient import TestClient

from core.bootstrap import migrate
from core.db import transaction
from core.passwords import encode_password
from main import app

PASSWORDS = {"admin": "admin-pass", "operator": "operator-pass", "viewer": "viewer-pass"}
RESET_TABLES = (
    "roast_dispositions", "blind_cups", "roast_scores", "roast_warnings",
    "roast_probe_segments", "roast_traces", "calibration_roasts",
    "roast_batches", "blends", "jobs", "audit_events", "users",
)


@pytest.fixture(scope="session", autouse=True)
def database():
    migrate()
    yield


@pytest.fixture(autouse=True)
def clean_database():
    with transaction() as conn:
        for table in RESET_TABLES:
            conn.execute(f"TRUNCATE TABLE {table} RESTART IDENTITY CASCADE")
    yield


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth(client):
    def login(role: str) -> dict:
        with transaction() as conn:
            conn.execute(
                "INSERT INTO users(username,password,role) VALUES (%s,%s,%s)",
                (role, encode_password(PASSWORDS[role]), role),
            )
        response = client.post("/auth/login", json={"username": role, "password": PASSWORDS[role]})
        assert response.status_code == 200, response.text
        token = response.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    return login


def make_blend(client, headers, code="BROWN-42"):
    response = client.post("/blends", headers=headers, json={
        "code": code, "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35,
    })
    assert response.status_code == 201, response.text
    return response.json()


def make_batch(client, headers, code="BR-TEST-01", blend="BROWN-42", roaster="drum-a"):
    response = client.post("/roasts", headers=headers, json={
        "code": code, "blend_code": blend, "roaster": roaster,
        "roasted_at": "2026-11-29T08:10:00+08:00", "green_weight_g": 3600,
    })
    assert response.status_code == 201, response.text
    return response.json()
