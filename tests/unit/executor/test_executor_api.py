"""Tests for the Executor Flask API endpoints."""

from __future__ import annotations

import pytest
from flask.testing import FlaskClient

from executor.app import create_executor_app


@pytest.fixture
def client() -> FlaskClient:
    app = create_executor_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


class TestRegisterNode:
    def test_register_returns_201(self, client: FlaskClient):
        resp = client.post("/api/v1/nodes", json={
            "total_gpus": 8, "total_memory_mb": 65536,
        })
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["total_gpus"] == 8
        assert data["available_gpus"] == 8
        assert "id" in data

    def test_register_defaults(self, client: FlaskClient):
        resp = client.post("/api/v1/nodes", json={})
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["total_gpus"] == 8
        assert data["total_memory_mb"] == 65536

    def test_register_invalid_resources_returns_400(self, client: FlaskClient):
        resp = client.post("/api/v1/nodes", json={"total_gpus": 0})
        assert resp.status_code == 400


class TestListNodes:
    def test_list_empty(self, client: FlaskClient):
        resp = client.get("/api/v1/nodes")
        assert resp.status_code == 200
        assert resp.get_json() == []

    def test_list_after_register(self, client: FlaskClient):
        client.post("/api/v1/nodes", json={"total_gpus": 8, "total_memory_mb": 65536})
        client.post("/api/v1/nodes", json={"total_gpus": 4, "total_memory_mb": 32768})
        resp = client.get("/api/v1/nodes")
        assert len(resp.get_json()) == 2


class TestGetNode:
    def test_get_existing(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={"total_gpus": 8, "total_memory_mb": 65536})
        node_id = create_resp.get_json()["id"]

        resp = client.get(f"/api/v1/nodes/{node_id}")
        assert resp.status_code == 200
        assert resp.get_json()["id"] == node_id

    def test_get_nonexistent_returns_404(self, client: FlaskClient):
        resp = client.get("/api/v1/nodes/nonexistent")
        assert resp.status_code == 404


class TestAllocateNode:
    def test_allocate_success(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={"total_gpus": 8, "total_memory_mb": 65536})
        node_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/nodes/{node_id}/allocate", json={
            "job_id": "j1", "gpus": 4, "memory_mb": 32768,
        })
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "allocated"

        node_resp = client.get(f"/api/v1/nodes/{node_id}")
        assert node_resp.get_json()["available_gpus"] == 4

    def test_allocate_insufficient_returns_409(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={"total_gpus": 4, "total_memory_mb": 16384})
        node_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/nodes/{node_id}/allocate", json={
            "job_id": "j1", "gpus": 8, "memory_mb": 1024,
        })
        assert resp.status_code == 409

    def test_allocate_missing_fields_returns_400(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={})
        node_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/nodes/{node_id}/allocate", json={"job_id": "j1"})
        assert resp.status_code == 400

    def test_allocate_no_body_returns_400(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={})
        node_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/nodes/{node_id}/allocate")
        assert resp.status_code == 400

    def test_allocate_nonexistent_node_returns_404(self, client: FlaskClient):
        resp = client.post("/api/v1/nodes/bogus/allocate", json={
            "job_id": "j1", "gpus": 1, "memory_mb": 1024,
        })
        assert resp.status_code == 404


class TestReleaseNode:
    def test_release_success(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={"total_gpus": 8, "total_memory_mb": 65536})
        node_id = create_resp.get_json()["id"]

        client.post(f"/api/v1/nodes/{node_id}/allocate", json={
            "job_id": "j1", "gpus": 4, "memory_mb": 32768,
        })

        resp = client.post(f"/api/v1/nodes/{node_id}/release", json={"job_id": "j1"})
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "released"

    def test_release_wrong_job_id_returns_409(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={})
        node_id = create_resp.get_json()["id"]

        client.post(f"/api/v1/nodes/{node_id}/allocate", json={
            "job_id": "j1", "gpus": 4, "memory_mb": 32768,
        })

        resp = client.post(f"/api/v1/nodes/{node_id}/release", json={"job_id": "j2"})
        assert resp.status_code == 409

    def test_release_missing_body_returns_400(self, client: FlaskClient):
        create_resp = client.post("/api/v1/nodes", json={})
        node_id = create_resp.get_json()["id"]

        resp = client.post(f"/api/v1/nodes/{node_id}/release")
        assert resp.status_code == 400

    def test_release_nonexistent_node_returns_404(self, client: FlaskClient):
        resp = client.post("/api/v1/nodes/bogus/release", json={"job_id": "j1"})
        assert resp.status_code == 404


class TestExecutorHealth:
    def test_health(self, client: FlaskClient):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.get_json()["service"] == "executor"
