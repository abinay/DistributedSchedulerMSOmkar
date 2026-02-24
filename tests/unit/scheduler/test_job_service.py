"""Tests for JobService — the core orchestrator."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from common.exceptions import InvalidJobConfigError, JobNotFoundError
from common.models.job import JobConfig, JobStatus, Priority
from common.models.node import Node, NodeResources
from scheduler.repositories.job_repository import InMemoryJobRepository
from scheduler.repositories.queue_repository import InMemoryPriorityQueue
from scheduler.services.eviction_service import EvictionService
from scheduler.services.job_service import JobService
from scheduler.services.scheduling_service import PriorityFirstFitScheduler
from tests.conftest import make_node


def _build_service(nodes: list[Node] | None = None):
    """Helper that builds a full JobService with a configurable mock executor."""
    repo = InMemoryJobRepository()
    queue = InMemoryPriorityQueue()
    scheduler = PriorityFirstFitScheduler()
    executor = MagicMock()
    executor.get_available_nodes.return_value = nodes or []
    executor.assign_job.return_value = True
    executor.release_job.return_value = True
    eviction = EvictionService(scheduler, repo, executor)
    service = JobService(repo, queue, scheduler, eviction, executor)
    return service, repo, queue, executor


class TestJobServiceSubmit:
    def test_submit_runs_when_node_available(self):
        service, repo, _, executor = _build_service([make_node("n1")])
        config = JobConfig(gpus_required=2, memory_mb=4096, priority=Priority.HIGH)

        job = service.submit_job("train-gpt", config)

        assert job.status == JobStatus.RUNNING
        assert "n1" in job.assigned_node_ids
        executor.assign_job.assert_called_once()

    def test_submit_queued_when_no_nodes(self):
        service, *_ = _build_service([])
        job = service.submit_job("train", JobConfig())
        assert job.status == JobStatus.QUEUED

    def test_submit_empty_name_raises(self):
        service, *_ = _build_service()
        with pytest.raises(InvalidJobConfigError):
            service.submit_job("", JobConfig())

    def test_submit_whitespace_name_raises(self):
        service, *_ = _build_service()
        with pytest.raises(InvalidJobConfigError):
            service.submit_job("   ", JobConfig())

    def test_submit_name_stripped(self):
        service, *_ = _build_service()
        job = service.submit_job("  train  ", JobConfig())
        assert job.name == "train"

    def test_submit_multi_node_job(self):
        nodes = [make_node("n1"), make_node("n2")]
        service, repo, _, executor = _build_service(nodes)

        config = JobConfig(gpus_required=4, memory_mb=4096, num_nodes=2)
        job = service.submit_job("distributed-train", config)

        assert job.status == JobStatus.RUNNING
        assert len(job.assigned_node_ids) == 2
        assert executor.assign_job.call_count == 2

    def test_submit_multi_node_insufficient_queued(self):
        service, *_ = _build_service([make_node("n1")])
        config = JobConfig(gpus_required=4, num_nodes=3)
        job = service.submit_job("big-job", config)
        assert job.status == JobStatus.QUEUED

    def test_submit_multiple_jobs_fills_nodes(self):
        nodes = [make_node("n1"), make_node("n2")]
        service, _, _, executor = _build_service(nodes)

        j1 = service.submit_job("j1", JobConfig(gpus_required=4))
        assert j1.status == JobStatus.RUNNING

        j2 = service.submit_job("j2", JobConfig(gpus_required=4))
        assert j2.status == JobStatus.RUNNING


class TestJobServiceCancel:
    def test_cancel_running_job(self):
        service, _, _, executor = _build_service([make_node("n1")])
        job = service.submit_job("j1", JobConfig())

        cancelled = service.cancel_job(job.id)
        assert cancelled.status == JobStatus.CANCELLED
        assert cancelled.completed_at is not None
        executor.release_job.assert_called()

    def test_cancel_queued_job(self):
        service, _, queue, _ = _build_service([])
        job = service.submit_job("j1", JobConfig())
        assert job.status == JobStatus.QUEUED

        cancelled = service.cancel_job(job.id)
        assert cancelled.status == JobStatus.CANCELLED
        assert len(queue) == 0

    def test_cancel_nonexistent_raises(self):
        service, *_ = _build_service()
        with pytest.raises(JobNotFoundError):
            service.cancel_job("bogus")

    def test_cancel_completed_is_noop(self):
        service, *_ = _build_service([make_node("n1")])
        job = service.submit_job("j1", JobConfig())
        service.mark_completed(job.id)

        result = service.cancel_job(job.id)
        assert result.status == JobStatus.COMPLETED

    def test_cancel_already_cancelled_is_noop(self):
        service, *_ = _build_service([make_node("n1")])
        job = service.submit_job("j1", JobConfig())
        service.cancel_job(job.id)
        result = service.cancel_job(job.id)
        assert result.status == JobStatus.CANCELLED


class TestJobServiceComplete:
    def test_mark_completed_success(self):
        service, repo, *_ = _build_service([make_node("n1")])
        job = service.submit_job("j1", JobConfig())
        service.mark_completed(job.id)

        updated = repo.get(job.id)
        assert updated.status == JobStatus.COMPLETED
        assert updated.completed_at is not None
        assert updated.error is None

    def test_mark_completed_with_error(self):
        service, repo, *_ = _build_service([make_node("n1")])
        job = service.submit_job("j1", JobConfig())
        service.mark_completed(job.id, error="OOM killed")

        updated = repo.get(job.id)
        assert updated.status == JobStatus.FAILED
        assert updated.error == "OOM killed"

    def test_mark_completed_unknown_job_is_noop(self):
        service, *_ = _build_service()
        service.mark_completed("bogus")

    def test_mark_completed_already_terminal_is_noop(self):
        service, repo, *_ = _build_service([make_node("n1")])
        job = service.submit_job("j1", JobConfig())
        service.mark_completed(job.id)
        service.mark_completed(job.id, error="should not apply")

        updated = repo.get(job.id)
        assert updated.status == JobStatus.COMPLETED
        assert updated.error is None

    def test_completion_triggers_reschedule(self):
        node = make_node("n1")
        service, repo, _, executor = _build_service([node])

        j1 = service.submit_job("j1", JobConfig())
        assert j1.status == JobStatus.RUNNING

        executor.get_available_nodes.return_value = []
        j2 = service.submit_job("j2", JobConfig())
        assert j2.status == JobStatus.QUEUED

        executor.get_available_nodes.return_value = [node]
        service.mark_completed(j1.id)

        j2_updated = repo.get(j2.id)
        assert j2_updated.status == JobStatus.RUNNING


class TestJobServiceQuery:
    def test_get_job_found(self):
        service, *_ = _build_service()
        job = service.submit_job("j1", JobConfig())
        assert service.get_job(job.id) is not None

    def test_get_job_not_found(self):
        service, *_ = _build_service()
        assert service.get_job("missing") is None

    def test_get_all_jobs(self):
        service, *_ = _build_service()
        service.submit_job("j1", JobConfig())
        service.submit_job("j2", JobConfig())
        assert len(service.get_all_jobs()) == 2

    def test_get_jobs_by_status(self):
        service, *_ = _build_service([make_node("n1")])
        service.submit_job("j1", JobConfig())

        running = service.get_jobs_by_status(JobStatus.RUNNING)
        assert len(running) == 1

        queued = service.get_jobs_by_status(JobStatus.QUEUED)
        assert len(queued) == 0


class TestJobServiceEviction:
    def test_high_priority_evicts_low_priority(self):
        node = make_node("n1")
        service, repo, _, executor = _build_service([node])

        low = service.submit_job("low", JobConfig(priority=Priority.LOW))
        assert low.status == JobStatus.RUNNING

        executor.get_available_nodes.return_value = []
        executor.get_available_nodes.side_effect = [
            [],          # first call: no nodes available
            [node],      # after eviction: node freed
        ]

        critical = service.submit_job("critical", JobConfig(priority=Priority.CRITICAL))
        assert critical.status == JobStatus.RUNNING

        evicted_low = repo.get(low.id)
        assert evicted_low.status == JobStatus.EVICTED

    def test_same_priority_does_not_evict(self):
        service, repo, *_ = _build_service([make_node("n1")])

        first = service.submit_job("first", JobConfig(priority=Priority.MEDIUM))
        assert first.status == JobStatus.RUNNING

        service._executor.get_available_nodes.return_value = []
        second = service.submit_job("second", JobConfig(priority=Priority.MEDIUM))
        assert second.status == JobStatus.QUEUED

        first_check = repo.get(first.id)
        assert first_check.status == JobStatus.RUNNING
