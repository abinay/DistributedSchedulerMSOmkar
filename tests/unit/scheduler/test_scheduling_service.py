"""Tests for PriorityFirstFitScheduler."""

from __future__ import annotations

import pytest

from common.models.job import Priority
from scheduler.services.scheduling_service import PriorityFirstFitScheduler
from tests.conftest import make_job, make_node


class TestPriorityFirstFitScheduler:
    def setup_method(self):
        self.scheduler = PriorityFirstFitScheduler()

    def test_single_node_fit(self):
        job = make_job(gpus=2, memory=4096)
        nodes = [make_node("n1")]
        assert self.scheduler.schedule(job, nodes) == ["n1"]

    def test_no_fit_returns_none(self):
        job = make_job(gpus=16, memory=4096)
        nodes = [make_node("n1", gpus=8)]
        assert self.scheduler.schedule(job, nodes) is None

    def test_empty_nodes_returns_none(self):
        job = make_job()
        assert self.scheduler.schedule(job, []) is None

    def test_multi_node_job_success(self):
        job = make_job(gpus=4, memory=4096, num_nodes=2)
        nodes = [make_node("n1"), make_node("n2"), make_node("n3")]
        result = self.scheduler.schedule(job, nodes)
        assert result == ["n1", "n2"]

    def test_multi_node_insufficient_nodes(self):
        job = make_job(gpus=4, memory=4096, num_nodes=3)
        nodes = [make_node("n1"), make_node("n2")]
        assert self.scheduler.schedule(job, nodes) is None

    def test_memory_constraint_prevents_fit(self):
        job = make_job(gpus=1, memory=999999)
        nodes = [make_node("n1", memory=65536)]
        assert self.scheduler.schedule(job, nodes) is None

    def test_gpu_constraint_prevents_fit(self):
        job = make_job(gpus=16)
        nodes = [make_node("n1", gpus=8)]
        assert self.scheduler.schedule(job, nodes) is None

    def test_skips_nodes_without_capacity(self):
        job = make_job(gpus=4, memory=4096)
        nodes = [
            make_node("n1", available_gpus=1),
            make_node("n2", available_gpus=8),
        ]
        assert self.scheduler.schedule(job, nodes) == ["n2"]

    def test_multi_node_skips_small_nodes(self):
        job = make_job(gpus=4, memory=4096, num_nodes=2)
        nodes = [
            make_node("n1", gpus=2),
            make_node("n2", gpus=8),
            make_node("n3", gpus=8),
        ]
        assert self.scheduler.schedule(job, nodes) == ["n2", "n3"]

    def test_exact_fit(self):
        job = make_job(gpus=8, memory=65536)
        nodes = [make_node("n1", gpus=8, memory=65536)]
        assert self.scheduler.schedule(job, nodes) == ["n1"]

    def test_should_evict_higher_priority(self):
        high = make_job(priority=Priority.CRITICAL)
        low = make_job(priority=Priority.LOW)
        assert self.scheduler.should_evict(high, low) is True

    def test_should_not_evict_same_priority(self):
        j1 = make_job(priority=Priority.MEDIUM)
        j2 = make_job(priority=Priority.MEDIUM)
        assert self.scheduler.should_evict(j1, j2) is False

    def test_should_not_evict_lower_priority(self):
        low = make_job(priority=Priority.LOW)
        high = make_job(priority=Priority.HIGH)
        assert self.scheduler.should_evict(low, high) is False

    def test_should_evict_one_level_higher(self):
        high = make_job(priority=Priority.HIGH)
        medium = make_job(priority=Priority.MEDIUM)
        assert self.scheduler.should_evict(high, medium) is True
