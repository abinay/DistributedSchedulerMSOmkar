from __future__ import annotations

from typing import Optional, Protocol

from common.models.job import Job, JobStatus
from common.interfaces.scheduler_interface import SchedulerInterface
from scheduler.repositories.job_repository import InMemoryJobRepository


class ExecutorClientProtocol(Protocol):
    """Minimal protocol for the executor client dependency."""

    def release_job(self, node_id: str, job_id: str) -> bool: ...


class EvictionService:
    """Finds and evicts the minimum set of lowest-priority running jobs
    to free resources for a higher-priority queued job."""

    def __init__(
        self,
        scheduler: SchedulerInterface,
        job_repository: InMemoryJobRepository,
        executor_client: ExecutorClientProtocol,
    ) -> None:
        self._scheduler = scheduler
        self._job_repo = job_repository
        self._executor_client = executor_client

    def find_eviction_candidates(self, high_priority_job: Job) -> Optional[list[Job]]:
        """Find the minimal set of lowest-priority running jobs to evict.

        Returns a list of jobs to evict, or None if eviction cannot free enough resources.
        Uses the priority-bucketed index so iteration is O(R) with no sort.
        """
        running_asc = self._job_repo.get_running_jobs_by_priority_asc()

        candidates: list[Job] = []
        freed_gpus = 0
        freed_memory = 0
        needed_gpus = high_priority_job.total_gpus_required
        needed_memory = high_priority_job.total_memory_required

        for running_job in running_asc:
            if not self._scheduler.should_evict(high_priority_job, running_job):
                continue

            candidates.append(running_job)
            freed_gpus += running_job.total_gpus_required
            freed_memory += running_job.total_memory_required

            if freed_gpus >= needed_gpus and freed_memory >= needed_memory:
                return candidates

        return None

    def evict(self, jobs_to_evict: list[Job]) -> None:
        """Mark jobs as evicted and release their node allocations."""
        for job in jobs_to_evict:
            job.status = JobStatus.EVICTED
            self._job_repo.save(job)
            for node_id in job.assigned_node_ids:
                self._executor_client.release_job(node_id, job.id)
