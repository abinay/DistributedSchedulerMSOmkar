"""Tests for the Scheduler Flask API endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from flask.testing import FlaskClient

from scheduler.app import create_scheduler_app
from scheduler.config import SchedulerConfig


@pytest.fixture
def client() -> FlaskClient:
    """Create a test client with a mocked executor (no real HTTP calls)."""
    with patch("scheduler.clients.executor_client.requests") as mock_requests:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = []
        mock_requests.get.return_value = mock_resp
        mock_requests.post.return_value = mock_resp

        app = create_scheduler_app(SchedulerConfig(executor_base_url="http://fake:5001"))
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c


class TestSubmitJob:
    def test_submit_returns_201(self, client: FlaskClient):
        resp = client.post("/api/v1/jobs", json={
            "name": "train-bert",
            "config": {"gpus_required": 2, "priority": 2, "memory_mb": 8192},
        })
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["name"] == "train-bert"
        assert data["gpus_required"] == 2
        assert data["priority"] == 2
        assert "id" in data

    def test_submit_default_config(self, client: FlaskClient):
        resp = client.post("/api/v1/jobs", json={"name": "simple"})
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["gpus_required"] == 1
        assert data["memory_mb"] == 1024
        assert data["priority"] == 1  # MEDIUM

    def test_submit_missing_name_returns_400(self, client: FlaskClient):
        resp = client.post("/api/v1/jobs", json={"config": {}})
        assert resp.status_code == 400

    def test_submit_empty_body_returns_400(self, client: FlaskClient):
        resp = client.post("/api/v1/jobs", data="", content_type="application/json")
        assert resp.status_code == 400

    def test_submit_invalid_priority_returns_400(self, client: FlaskClient):
        resp = client.post("/api/v1/jobs", json={
            "name": "bad", "config": {"priority": 99},
        })
        assert resp.status_code == 400


class TestListJobs:
    def test_list_empty(self, client: FlaskClient):
        resp = client.get("/api/v1/jobs")
        assert resp.status_code == 200
        assert resp.get_json() == []

    def test_list_returns_submitted_jobs(self, client: FlaskClient):
        client.post("/api/v1/jobs", json={"name": "j1"})
        client.post("/api/v1/jobs", json={"name": "j2"})
        resp = client.get("/api/v1/jobs")
        assert len(resp.get_json()) == 2

    def test_filter_by_status(self, client: FlaskClient):
        client.post("/api/v1/jobs", json={"name": "j1"})
        resp = client.get("/api/v1/jobs?status=queued")
        assert resp.status_code == 200
        for j in resp.get_json():
            assert j["status"] == "queued"

    def test_filter_invalid_status_returns_400(self, client: FlaskClient):
        resp = client.get("/api/v1/jobs?status=bogus")
        assert resp.status_code == 400


class TestGetJob:
    def test_get_existing(self, client: FlaskClient):
        create_resp = client.post("/api/v1/jobs", json={"name": "j1"})
        job_id = create_resp.get_json()["id"]

        resp = client.get(f"/api/v1/jobs/{job_id}")
        assert resp.status_code == 200
        assert resp.get_json()["id"] == job_id

    def test_get_nonexistent_returns_404(self, client: FlaskClient):
        resp = client.get("/api/v1/jobs/nonexistent")
        assert resp.status_code == 404


class TestCancelJob:
    def test_cancel_queued(self, client: FlaskClient):
        create_resp = client.post("/api/v1/jobs", json={"name": "j1"})
        job_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/jobs/{job_id}/cancel")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "cancelled"

    def test_cancel_nonexistent_returns_404(self, client: FlaskClient):
        resp = client.post("/api/v1/jobs/nonexistent/cancel")
        assert resp.status_code == 404

    def test_cancel_already_cancelled(self, client: FlaskClient):
        create_resp = client.post("/api/v1/jobs", json={"name": "j1"})
        job_id = create_resp.get_json()["id"]

        client.post(f"/api/v1/jobs/{job_id}/cancel")
        resp = client.post(f"/api/v1/jobs/{job_id}/cancel")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "cancelled"


class TestCompleteJob:
    def test_complete_ok(self, client: FlaskClient):
        create_resp = client.post("/api/v1/jobs", json={"name": "j1"})
        job_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/jobs/{job_id}/complete")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "ok"

    def test_complete_with_error(self, client: FlaskClient):
        create_resp = client.post("/api/v1/jobs", json={"name": "j1"})
        job_id = create_resp.get_json()["id"]

        client.post(f"/api/v1/jobs/{job_id}/complete", json={"error": "OOM"})

        resp = client.get(f"/api/v1/jobs/{job_id}")
        data = resp.get_json()
        assert data["status"] == "failed"
        assert data["error"] == "OOM"


class TestHealth:
    def test_health_endpoint(self, client: FlaskClient):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["service"] == "scheduler"
