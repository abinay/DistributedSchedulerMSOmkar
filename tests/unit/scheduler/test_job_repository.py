"""Tests for InMemoryJobRepository with secondary indexes."""

from __future__ import annotations

import pytest

from common.models.job import JobStatus, Priority
from scheduler.repositories.job_repository import InMemoryJobRepository
from tests.conftest import make_job


class TestInMemoryJobRepository:
    def test_save_and_get(self, job_repo: InMemoryJobRepository):
        job = make_job("j1")
        job_repo.save(job)
        assert job_repo.get(job.id) is job

    def test_get_nonexistent_returns_none(self, job_repo: InMemoryJobRepository):
        assert job_repo.get("nope") is None

    def test_get_all(self, job_repo: InMemoryJobRepository):
        j1 = make_job("j1")
        j2 = make_job("j2")
        job_repo.save(j1)
        job_repo.save(j2)
        assert len(job_repo.get_all()) == 2

    def test_get_by_status(self, job_repo: InMemoryJobRepository):
        j1 = make_job("j1", status=JobStatus.RUNNING)
        j2 = make_job("j2", status=JobStatus.QUEUED)
        j3 = make_job("j3", status=JobStatus.RUNNING)
        job_repo.save(j1)
        job_repo.save(j2)
        job_repo.save(j3)

        running = job_repo.get_by_status(JobStatus.RUNNING)
        assert len(running) == 2
        assert all(j.status == JobStatus.RUNNING for j in running)

    def test_status_index_updated_on_transition(self, job_repo: InMemoryJobRepository):
        job = make_job("j1", status=JobStatus.QUEUED)
        job_repo.save(job)
        assert job_repo.count_by_status(JobStatus.QUEUED) == 1
        assert job_repo.count_by_status(JobStatus.RUNNING) == 0

        job.status = JobStatus.RUNNING
        job_repo.save(job)
        assert job_repo.count_by_status(JobStatus.QUEUED) == 0
        assert job_repo.count_by_status(JobStatus.RUNNING) == 1

    def test_get_running_jobs_by_priority_asc(self, job_repo: InMemoryJobRepository):
        high = make_job("high", priority=Priority.HIGH, status=JobStatus.RUNNING)
        low = make_job("low", priority=Priority.LOW, status=JobStatus.RUNNING)
        mid = make_job("mid", priority=Priority.MEDIUM, status=JobStatus.RUNNING)

        job_repo.save(high)
        job_repo.save(low)
        job_repo.save(mid)

        result = job_repo.get_running_jobs_by_priority_asc()
        priorities = [j.config.priority.value for j in result]
        assert priorities == sorted(priorities)

    def test_running_priority_index_excludes_non_running(self, job_repo: InMemoryJobRepository):
        running = make_job("running", priority=Priority.LOW, status=JobStatus.RUNNING)
        queued = make_job("queued", priority=Priority.LOW, status=JobStatus.QUEUED)
        job_repo.save(running)
        job_repo.save(queued)

        result = job_repo.get_running_jobs_by_priority_asc()
        assert len(result) == 1
        assert result[0].name == "running"

    def test_running_priority_index_updated_on_completion(self, job_repo: InMemoryJobRepository):
        job = make_job("j1", status=JobStatus.RUNNING)
        job_repo.save(job)
        assert len(job_repo.get_running_jobs_by_priority_asc()) == 1

        job.status = JobStatus.COMPLETED
        job_repo.save(job)
        assert len(job_repo.get_running_jobs_by_priority_asc()) == 0

    def test_delete(self, job_repo: InMemoryJobRepository):
        job = make_job("j1", status=JobStatus.RUNNING)
        job_repo.save(job)
        assert job_repo.delete(job.id) is True
        assert job_repo.get(job.id) is None
        assert job_repo.count_by_status(JobStatus.RUNNING) == 0

    def test_delete_nonexistent(self, job_repo: InMemoryJobRepository):
        assert job_repo.delete("nope") is False

    def test_count(self, job_repo: InMemoryJobRepository):
        assert job_repo.count() == 0
        job_repo.save(make_job("j1"))
        assert job_repo.count() == 1

    def test_overwrite_preserves_indexes(self, job_repo: InMemoryJobRepository):
        job = make_job("j1", status=JobStatus.QUEUED)
        job_repo.save(job)
        job.name = "j1-updated"
        job_repo.save(job)
        assert job_repo.count() == 1
        assert job_repo.get(job.id).name == "j1-updated"
