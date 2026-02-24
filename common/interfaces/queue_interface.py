from abc import ABC, abstractmethod
from typing import Optional

from common.models.job import Job


class JobQueueInterface(ABC):
    """Interface for the job priority queue."""

    @abstractmethod
    def push(self, job: Job) -> None:
        """Add a job to the queue."""

    @abstractmethod
    def pop(self) -> Optional[Job]:
        """Remove and return the highest-priority job, or None if empty."""

    @abstractmethod
    def peek(self) -> Optional[Job]:
        """Return the highest-priority job without removing it, or None if empty."""

    @abstractmethod
    def remove(self, job_id: str) -> Optional[Job]:
        """Remove a specific job by ID. Returns the job or None if not found."""

    @abstractmethod
    def list_all(self) -> list[Job]:
        """Return all jobs in priority order (highest first)."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of jobs in the queue."""

    @abstractmethod
    def is_empty(self) -> bool:
        """Return True if the queue is empty."""
