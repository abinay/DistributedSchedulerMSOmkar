from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Optional

from common.exceptions import (
    InvalidJobConfigError,
    JobNotFoundError,
)
from common.interfaces.queue_interface import JobQueueInterface
from common.interfaces.scheduler_interface import SchedulerInterface
from common.models.job import Job, JobConfig, JobStatus
from scheduler.clients.executor_client import ExecutorClient
from scheduler.repositories.job_repository import InMemoryJobRepository
from scheduler.services.eviction_service import EvictionService

logger = logging.getLogger(__name__)


class JobService:
    """Orchestrates the full job lifecycle: submission, scheduling, cancellation, completion."""

    def __init__(
        self,
        job_repository: InMemoryJobRepository,
        job_queue: JobQueueInterface,
        scheduler: SchedulerInterface,
        eviction_service: EvictionService,
        executor_client: ExecutorClient,
    ) -> None:
        self._repo = job_repository
        self._queue = job_queue
        self._scheduler = scheduler
        self._eviction = eviction_service
        self._executor = executor_client
        self._schedule_lock = threading.Lock()

    def submit_job(self, name: str, config: JobConfig) -> Job:
        if not name or not name.strip():
            raise InvalidJobConfigError("Job name must be non-empty")

        job = Job(name=name.strip(), config=config)
        job.status = JobStatus.QUEUED
        self._repo.save(job)
        self._queue.push(job)
        logger.info("Job %s (%s) submitted with priority %s", job.id, job.name, job.config.priority.name)
        self._try_schedule()
        return self._repo.get(job.id)  # type: ignore[return-value]

    def cancel_job(self, job_id: str) -> Job:
        job = self._repo.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        if job.is_terminal:
            return job

        if job.status == JobStatus.QUEUED:
            self._queue.remove(job_id)
        elif job.status == JobStatus.RUNNING:
            for node_id in job.assigned_node_ids:
                self._executor.release_job(node_id, job_id)

        job.status = JobStatus.CANCELLED
        job.completed_at = datetime.now(timezone.utc)
        self._repo.save(job)
        logger.info("Job %s cancelled", job_id)

        if job.assigned_node_ids:
            self._try_schedule()

        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._repo.get(job_id)

    def get_all_jobs(self) -> list[Job]:
        return self._repo.get_all()

    def get_jobs_by_status(self, status: JobStatus) -> list[Job]:
        return self._repo.get_by_status(status)

    def mark_completed(self, job_id: str, error: Optional[str] = None) -> None:
        job = self._repo.get(job_id)
        if job is None:
            logger.warning("Attempted to complete unknown job %s", job_id)
            return
        if job.is_terminal:
            return

        for node_id in job.assigned_node_ids:
            self._executor.release_job(node_id, job_id)

        job.status = JobStatus.FAILED if error else JobStatus.COMPLETED
        job.completed_at = datetime.now(timezone.utc)
        job.error = error
        job.assigned_node_ids = []
        self._repo.save(job)
        logger.info("Job %s marked as %s", job_id, job.status.value)

        self._try_schedule()

    def _try_schedule(self) -> None:
        """Attempt to schedule queued jobs onto available nodes.

        Acquires a lock to prevent concurrent scheduling decisions that could
        double-book nodes. Loops until no more jobs can be scheduled.
        """
        with self._schedule_lock:
            while True:
                job = self._queue.peek()
                if job is None:
                    break

                nodes = self._executor.get_available_nodes()
                assigned = self._scheduler.schedule(job, nodes)

                if assigned is not None:
                    self._queue.pop()
                    self._assign_job(job, assigned)
                    continue

                candidates = self._eviction.find_eviction_candidates(job)
                if candidates is not None:
                    self._eviction.evict(candidates)
                    nodes = self._executor.get_available_nodes()
                    assigned = self._scheduler.schedule(job, nodes)
                    if assigned is not None:
                        self._queue.pop()
                        self._assign_job(job, assigned)
                        continue

                break

    def _assign_job(self, job: Job, node_ids: list[str]) -> None:
        job.status = JobStatus.RUNNING
        job.assigned_node_ids = node_ids
        job.started_at = datetime.now(timezone.utc)
        self._repo.save(job)

        for nid in node_ids:
            self._executor.assign_job(
                nid,
                job.id,
                job.config.gpus_required,
                job.config.memory_mb,
                job.config.run_time_in_seconds,
            )
        logger.info("Job %s assigned to nodes %s", job.id, node_ids)
