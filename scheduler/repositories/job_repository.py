from __future__ import annotations

import threading
from collections import defaultdict
from typing import Optional

from common.models.job import Job, JobStatus


class InMemoryJobRepository:
    """Thread-safe in-memory job store with secondary indexes for O(R) status lookups.

    Since Job objects are mutable and may be mutated in-place before save(),
    we track the last-persisted status in a separate dict to correctly update indexes.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._saved_status: dict[str, JobStatus] = {}
        self._by_status: dict[JobStatus, set[str]] = defaultdict(set)
        self._running_by_priority: dict[int, set[str]] = defaultdict(set)
        self._lock = threading.RLock()

    def save(self, job: Job) -> Job:
        with self._lock:
            prev_status = self._saved_status.get(job.id)

            if prev_status is not None and prev_status != job.status:
                self._by_status[prev_status].discard(job.id)
                if prev_status == JobStatus.RUNNING:
                    self._running_by_priority[job.config.priority.value].discard(job.id)

            self._jobs[job.id] = job
            self._saved_status[job.id] = job.status
            self._by_status[job.status].add(job.id)
            if job.status == JobStatus.RUNNING:
                self._running_by_priority[job.config.priority.value].add(job.id)
            return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_all(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def get_by_status(self, status: JobStatus) -> list[Job]:
        with self._lock:
            return [self._jobs[jid] for jid in self._by_status.get(status, set())]

    def get_running_jobs_by_priority_asc(self) -> list[Job]:
        """Return running jobs sorted by priority ascending (lowest first).

        Uses the priority-bucketed index so no sorting is needed — O(R).
        """
        with self._lock:
            result: list[Job] = []
            for prio in sorted(self._running_by_priority.keys()):
                for jid in self._running_by_priority[prio]:
                    result.append(self._jobs[jid])
            return result

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                return False
            prev_status = self._saved_status.pop(job.id, None)
            if prev_status is not None:
                self._by_status[prev_status].discard(job.id)
                if prev_status == JobStatus.RUNNING:
                    self._running_by_priority[job.config.priority.value].discard(job.id)
            return True

    def count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def count_by_status(self, status: JobStatus) -> int:
        with self._lock:
            return len(self._by_status.get(status, set()))
