"""Integration tests that wire both Scheduler and Executor apps together.

Uses a DirectExecutorClient that calls into the executor's NodeService
directly instead of making HTTP calls, avoiding Flask context conflicts.
"""

from __future__ import annotations

import pytest

from common.models.job import JobStatus, Priority
from common.models.node import Node, NodeResources, NodeStatus
from executor.app import create_executor_app
from executor.services.node_service import NodeService
from scheduler.app import create_scheduler_app
from scheduler.clients.executor_client import ExecutorClient
from scheduler.config import SchedulerConfig


class DirectExecutorClient(ExecutorClient):
    """Replaces HTTP calls with direct in-process calls to NodeService."""

    def __init__(self, node_service: NodeService):
        super().__init__("http://unused")
        self._ns = node_service

    def get_available_nodes(self) -> list[Node]:
        return self._ns.get_available_nodes()

    def assign_job(self, node_id, job_id, gpus, memory_mb, run_time_in_seconds=10.0) -> bool:
        try:
            return self._ns.allocate(
                node_id, gpus=gpus, memory_mb=memory_mb,
                job_id=job_id, run_time_in_seconds=run_time_in_seconds,
            )
        except Exception:
            return False

    def release_job(self, node_id, job_id) -> bool:
        try:
            return self._ns.release(node_id, job_id)
        except Exception:
            return False


@pytest.fixture
def env():
    """Set up scheduler app + node_service wired together via DirectExecutorClient."""
    executor_app = create_executor_app()
    executor_app.config["TESTING"] = True
    node_service: NodeService = executor_app.extensions["node_service"]

    direct_client = DirectExecutorClient(node_service)

    scheduler_app = create_scheduler_app(SchedulerConfig())
    scheduler_app.config["TESTING"] = True

    job_service = scheduler_app.extensions["job_service"]
    job_service._executor = direct_client
    job_service._eviction._executor_client = direct_client

    with scheduler_app.test_client() as scheduler_tc:
        yield scheduler_tc, node_service


class TestFullWorkflow:
    def test_register_node_submit_job_runs(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=8, total_memory_mb=65536)

        resp = scheduler.post("/api/v1/jobs", json={
            "name": "train-llama",
            "config": {"gpus_required": 4, "memory_mb": 16384, "priority": 2},
        })
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["status"] == "running"
        assert len(data["assigned_node_ids"]) == 1

    def test_job_queued_then_runs_after_completion(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=4, total_memory_mb=16384)

        r1 = scheduler.post("/api/v1/jobs", json={
            "name": "j1", "config": {"gpus_required": 4, "memory_mb": 16384},
        })
        j1 = r1.get_json()
        assert j1["status"] == "running"

        r2 = scheduler.post("/api/v1/jobs", json={
            "name": "j2", "config": {"gpus_required": 4, "memory_mb": 16384},
        })
        j2 = r2.get_json()
        assert j2["status"] == "queued"

        scheduler.post(f"/api/v1/jobs/{j1['id']}/complete")

        r3 = scheduler.get(f"/api/v1/jobs/{j2['id']}")
        assert r3.get_json()["status"] == "running"

    def test_high_priority_evicts_low_priority(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=4, total_memory_mb=16384)

        r1 = scheduler.post("/api/v1/jobs", json={
            "name": "low",
            "config": {"gpus_required": 4, "memory_mb": 16384, "priority": 0},
        })
        low_job = r1.get_json()
        assert low_job["status"] == "running"

        r2 = scheduler.post("/api/v1/jobs", json={
            "name": "critical",
            "config": {"gpus_required": 4, "memory_mb": 16384, "priority": 3},
        })
        critical_job = r2.get_json()
        assert critical_job["status"] == "running"

        r3 = scheduler.get(f"/api/v1/jobs/{low_job['id']}")
        assert r3.get_json()["status"] == "evicted"

    def test_cancel_running_frees_node(self, env):
        scheduler, ns = env
        node = ns.register_node(total_gpus=4, total_memory_mb=16384)

        r1 = scheduler.post("/api/v1/jobs", json={
            "name": "j1", "config": {"gpus_required": 4, "memory_mb": 16384},
        })
        j1 = r1.get_json()
        assert j1["status"] == "running"

        scheduler.post(f"/api/v1/jobs/{j1['id']}/cancel")
        assert scheduler.get(f"/api/v1/jobs/{j1['id']}").get_json()["status"] == "cancelled"

        updated_node = ns.get_node(node.id)
        assert updated_node.resources.available_gpus == 4

    def test_multi_node_job(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=8, total_memory_mb=65536)
        ns.register_node(total_gpus=8, total_memory_mb=65536)

        resp = scheduler.post("/api/v1/jobs", json={
            "name": "distributed-train",
            "config": {"gpus_required": 4, "memory_mb": 16384, "num_nodes": 2},
        })
        data = resp.get_json()
        assert data["status"] == "running"
        assert len(data["assigned_node_ids"]) == 2

    def test_job_with_error(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=8, total_memory_mb=65536)

        r1 = scheduler.post("/api/v1/jobs", json={"name": "failing"})
        j1 = r1.get_json()

        scheduler.post(f"/api/v1/jobs/{j1['id']}/complete", json={"error": "CUDA OOM"})

        resp = scheduler.get(f"/api/v1/jobs/{j1['id']}")
        data = resp.get_json()
        assert data["status"] == "failed"
        assert data["error"] == "CUDA OOM"

    def test_multiple_queued_jobs_scheduled_in_priority_order(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=4, total_memory_mb=65536)

        r_block = scheduler.post("/api/v1/jobs", json={
            "name": "blocker",
            "config": {"gpus_required": 4, "memory_mb": 1024, "priority": 3},
        })
        blocker = r_block.get_json()
        assert blocker["status"] == "running"

        r_low = scheduler.post("/api/v1/jobs", json={
            "name": "low", "config": {"gpus_required": 4, "priority": 0},
        })
        r_high = scheduler.post("/api/v1/jobs", json={
            "name": "high", "config": {"gpus_required": 4, "priority": 2},
        })
        assert r_low.get_json()["status"] == "queued"
        assert r_high.get_json()["status"] == "queued"

        scheduler.post(f"/api/v1/jobs/{blocker['id']}/complete")

        high_job = scheduler.get(f"/api/v1/jobs/{r_high.get_json()['id']}").get_json()
        low_job = scheduler.get(f"/api/v1/jobs/{r_low.get_json()['id']}").get_json()

        assert high_job["status"] == "running"
        assert low_job["status"] == "queued"

    def test_cancel_queued_job_does_not_affect_running(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=4, total_memory_mb=16384)

        r1 = scheduler.post("/api/v1/jobs", json={
            "name": "running-job", "config": {"gpus_required": 4, "memory_mb": 16384},
        })
        j1 = r1.get_json()
        assert j1["status"] == "running"

        r2 = scheduler.post("/api/v1/jobs", json={
            "name": "queued-job", "config": {"gpus_required": 4, "memory_mb": 16384},
        })
        j2 = r2.get_json()
        assert j2["status"] == "queued"

        scheduler.post(f"/api/v1/jobs/{j2['id']}/cancel")

        j1_check = scheduler.get(f"/api/v1/jobs/{j1['id']}").get_json()
        assert j1_check["status"] == "running"

    def test_evicted_job_does_not_get_rescheduled(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=4, total_memory_mb=16384)

        r_low = scheduler.post("/api/v1/jobs", json={
            "name": "low", "config": {"gpus_required": 4, "memory_mb": 16384, "priority": 0},
        })
        low = r_low.get_json()

        r_crit = scheduler.post("/api/v1/jobs", json={
            "name": "critical", "config": {"gpus_required": 4, "memory_mb": 16384, "priority": 3},
        })
        crit = r_crit.get_json()
        assert crit["status"] == "running"
        assert scheduler.get(f"/api/v1/jobs/{low['id']}").get_json()["status"] == "evicted"

        scheduler.post(f"/api/v1/jobs/{crit['id']}/complete")

        low_check = scheduler.get(f"/api/v1/jobs/{low['id']}").get_json()
        assert low_check["status"] == "evicted"

    def test_complete_then_next_queued_job_fills_node(self, env):
        scheduler, ns = env
        ns.register_node(total_gpus=4, total_memory_mb=16384)

        r1 = scheduler.post("/api/v1/jobs", json={
            "name": "j1", "config": {"gpus_required": 4, "memory_mb": 8192},
        })
        r2 = scheduler.post("/api/v1/jobs", json={
            "name": "j2", "config": {"gpus_required": 4, "memory_mb": 8192},
        })
        r3 = scheduler.post("/api/v1/jobs", json={
            "name": "j3", "config": {"gpus_required": 4, "memory_mb": 8192},
        })
        assert r1.get_json()["status"] == "running"
        assert r2.get_json()["status"] == "queued"
        assert r3.get_json()["status"] == "queued"

        scheduler.post(f"/api/v1/jobs/{r1.get_json()['id']}/complete")
        assert scheduler.get(f"/api/v1/jobs/{r2.get_json()['id']}").get_json()["status"] == "running"
        assert scheduler.get(f"/api/v1/jobs/{r3.get_json()['id']}").get_json()["status"] == "queued"

        scheduler.post(f"/api/v1/jobs/{r2.get_json()['id']}/complete")
        assert scheduler.get(f"/api/v1/jobs/{r3.get_json()['id']}").get_json()["status"] == "running"
