"""Tests for EvictionService."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from common.models.job import JobStatus, Priority
from scheduler.repositories.job_repository import InMemoryJobRepository
from scheduler.services.eviction_service import EvictionService
from scheduler.services.scheduling_service import PriorityFirstFitScheduler
from tests.conftest import make_job


class TestEvictionService:
    def setup_method(self):
        self.repo = InMemoryJobRepository()
        self.scheduler = PriorityFirstFitScheduler()
        self.executor = MagicMock()
        self.service = EvictionService(self.scheduler, self.repo, self.executor)

    def _running_job(self, name, gpus=4, priority=Priority.LOW, node_ids=None):
        job = make_job(name, gpus=gpus, priority=priority, status=JobStatus.RUNNING)
        job.assigned_node_ids = node_ids or ["n1"]
        self.repo.save(job)
        return job

    def test_find_candidates_single_low_priority_victim(self):
        low = self._running_job("low", gpus=4, priority=Priority.LOW)
        high = make_job("high", gpus=4, priority=Priority.CRITICAL)

        candidates = self.service.find_eviction_candidates(high)
        assert candidates is not None
        assert len(candidates) == 1
        assert candidates[0].id == low.id

    def test_find_candidates_multiple_victims(self):
        self._running_job("low1", gpus=2, priority=Priority.LOW)
        self._running_job("low2", gpus=2, priority=Priority.LOW)
        critical = make_job("critical", gpus=4, priority=Priority.CRITICAL)

        candidates = self.service.find_eviction_candidates(critical)
        assert candidates is not None
        assert len(candidates) == 2

    def test_find_candidates_returns_none_when_same_priority(self):
        self._running_job("same", gpus=4, priority=Priority.HIGH)
        queued = make_job("new", gpus=4, priority=Priority.HIGH)

        assert self.service.find_eviction_candidates(queued) is None

    def test_find_candidates_returns_none_when_lower_priority(self):
        self._running_job("high", gpus=4, priority=Priority.HIGH)
        low = make_job("low", gpus=4, priority=Priority.LOW)

        assert self.service.find_eviction_candidates(low) is None

    def test_find_candidates_returns_none_insufficient_resources(self):
        self._running_job("low", gpus=2, priority=Priority.LOW)
        huge = make_job("huge", gpus=16, priority=Priority.CRITICAL)

        assert self.service.find_eviction_candidates(huge) is None

    def test_find_candidates_no_running_jobs(self):
        job = make_job("new", gpus=4, priority=Priority.CRITICAL)
        assert self.service.find_eviction_candidates(job) is None

    def test_find_candidates_evicts_lowest_first(self):
        low = self._running_job("low", gpus=4, priority=Priority.LOW)
        med = self._running_job("med", gpus=4, priority=Priority.MEDIUM)

        critical = make_job("crit", gpus=4, priority=Priority.CRITICAL)
        candidates = self.service.find_eviction_candidates(critical)

        assert candidates is not None
        assert len(candidates) == 1
        assert candidates[0].id == low.id

    def test_find_candidates_multi_node_job(self):
        self._running_job("low1", gpus=4, priority=Priority.LOW, node_ids=["n1"])
        self._running_job("low2", gpus=4, priority=Priority.LOW, node_ids=["n2"])
        high = make_job("high", gpus=4, priority=Priority.CRITICAL, num_nodes=2)

        candidates = self.service.find_eviction_candidates(high)
        assert candidates is not None
        assert len(candidates) == 2

    def test_evict_marks_status_and_releases_nodes(self):
        job = self._running_job("victim", gpus=4, priority=Priority.LOW, node_ids=["n1", "n2"])

        self.service.evict([job])

        updated = self.repo.get(job.id)
        assert updated.status == JobStatus.EVICTED
        assert self.executor.release_job.call_count == 2
        self.executor.release_job.assert_any_call("n1", job.id)
        self.executor.release_job.assert_any_call("n2", job.id)

    def test_evict_multiple_jobs(self):
        j1 = self._running_job("j1", gpus=2, priority=Priority.LOW, node_ids=["n1"])
        j2 = self._running_job("j2", gpus=2, priority=Priority.LOW, node_ids=["n2"])

        self.service.evict([j1, j2])

        assert self.repo.get(j1.id).status == JobStatus.EVICTED
        assert self.repo.get(j2.id).status == JobStatus.EVICTED
        assert self.executor.release_job.call_count == 2

    def test_evict_empty_list_is_noop(self):
        self.service.evict([])
        self.executor.release_job.assert_not_called()

    def test_find_candidates_stops_early_once_enough_freed(self):
        self._running_job("low1", gpus=8, priority=Priority.LOW, node_ids=["n1"])
        self._running_job("low2", gpus=8, priority=Priority.LOW, node_ids=["n2"])

        job = make_job("new", gpus=4, priority=Priority.CRITICAL)
        candidates = self.service.find_eviction_candidates(job)

        assert candidates is not None
        assert len(candidates) == 1
