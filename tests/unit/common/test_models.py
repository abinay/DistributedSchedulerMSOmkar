"""Tests for common domain models."""

from __future__ import annotations

import pytest

from common.models.job import Job, JobConfig, JobStatus, Priority
from common.models.node import Node, NodeResources, NodeStatus


class TestJobConfig:
    def test_defaults(self):
        cfg = JobConfig()
        assert cfg.gpus_required == 1
        assert cfg.memory_mb == 1024
        assert cfg.priority == Priority.MEDIUM
        assert cfg.num_nodes == 1
        assert cfg.run_time_in_seconds == 10.0

    def test_custom_values(self):
        cfg = JobConfig(gpus_required=4, memory_mb=8192, priority=Priority.CRITICAL, num_nodes=2)
        assert cfg.gpus_required == 4
        assert cfg.num_nodes == 2

    def test_invalid_gpus_raises(self):
        with pytest.raises(ValueError, match="gpus_required"):
            JobConfig(gpus_required=0)

    def test_invalid_memory_raises(self):
        with pytest.raises(ValueError, match="memory_mb"):
            JobConfig(memory_mb=-1)

    def test_invalid_num_nodes_raises(self):
        with pytest.raises(ValueError, match="num_nodes"):
            JobConfig(num_nodes=0)

    def test_invalid_run_time_raises(self):
        with pytest.raises(ValueError, match="run_time_in_seconds"):
            JobConfig(run_time_in_seconds=0)

    def test_negative_run_time_raises(self):
        with pytest.raises(ValueError, match="run_time_in_seconds"):
            JobConfig(run_time_in_seconds=-5)

    def test_custom_run_time(self):
        cfg = JobConfig(run_time_in_seconds=30.5)
        assert cfg.run_time_in_seconds == 30.5

    def test_int_priority_coerced(self):
        cfg = JobConfig(priority=3)
        assert cfg.priority == Priority.CRITICAL


class TestJob:
    def test_default_id_generated(self):
        j = Job(name="a", config=JobConfig())
        assert j.id is not None
        assert len(j.id) > 0

    def test_unique_ids(self):
        j1 = Job(name="a", config=JobConfig())
        j2 = Job(name="b", config=JobConfig())
        assert j1.id != j2.id

    def test_initial_status(self):
        j = Job(name="a", config=JobConfig())
        assert j.status == JobStatus.PENDING

    def test_is_terminal_for_completed(self):
        j = Job(name="a", config=JobConfig())
        for status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.EVICTED):
            j.status = status
            assert j.is_terminal is True

    def test_is_terminal_false_for_active(self):
        j = Job(name="a", config=JobConfig())
        for status in (JobStatus.PENDING, JobStatus.QUEUED, JobStatus.RUNNING):
            j.status = status
            assert j.is_terminal is False

    def test_total_gpus_required(self):
        j = Job(name="a", config=JobConfig(gpus_required=4, num_nodes=3))
        assert j.total_gpus_required == 12

    def test_total_memory_required(self):
        j = Job(name="a", config=JobConfig(memory_mb=2048, num_nodes=2))
        assert j.total_memory_required == 4096

    def test_created_at_set(self):
        j = Job(name="a", config=JobConfig())
        assert j.created_at is not None

    def test_optional_fields_default_none(self):
        j = Job(name="a", config=JobConfig())
        assert j.started_at is None
        assert j.completed_at is None
        assert j.error is None
        assert j.assigned_node_ids == []


class TestNodeResources:
    def test_valid(self):
        nr = NodeResources(total_gpus=8, total_memory_mb=65536, available_gpus=8, available_memory_mb=65536)
        assert nr.total_gpus == 8

    def test_negative_total_raises(self):
        with pytest.raises(ValueError):
            NodeResources(total_gpus=-1, total_memory_mb=100, available_gpus=0, available_memory_mb=0)


class TestNode:
    def test_can_fit_success(self):
        n = Node(resources=NodeResources(8, 65536, 8, 65536))
        assert n.can_fit(4, 32768) is True

    def test_can_fit_gpu_exceeded(self):
        n = Node(resources=NodeResources(8, 65536, 2, 65536))
        assert n.can_fit(4, 1024) is False

    def test_can_fit_memory_exceeded(self):
        n = Node(resources=NodeResources(8, 65536, 8, 1024))
        assert n.can_fit(1, 2048) is False

    def test_can_fit_offline_returns_false(self):
        n = Node(status=NodeStatus.OFFLINE, resources=NodeResources(8, 65536, 8, 65536))
        assert n.can_fit(1, 1024) is False

    def test_allocate_reduces_resources(self):
        n = Node(resources=NodeResources(8, 65536, 8, 65536))
        n.allocate(3, 16384)
        assert n.resources.available_gpus == 5
        assert n.resources.available_memory_mb == 65536 - 16384

    def test_allocate_exceeding_raises(self):
        n = Node(resources=NodeResources(8, 65536, 2, 1024))
        with pytest.raises(ValueError):
            n.allocate(4, 512)

    def test_release_restores_resources(self):
        n = Node(resources=NodeResources(8, 65536, 4, 32768))
        n.release(4, 32768)
        assert n.resources.available_gpus == 8
        assert n.resources.available_memory_mb == 65536

    def test_release_capped_at_total(self):
        n = Node(resources=NodeResources(8, 65536, 8, 65536))
        n.release(4, 32768)
        assert n.resources.available_gpus == 8
        assert n.resources.available_memory_mb == 65536

    def test_default_id_generated(self):
        n = Node()
        assert n.id is not None
