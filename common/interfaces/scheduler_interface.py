from abc import ABC, abstractmethod
from typing import Optional

from common.models.job import Job
from common.models.node import Node


class SchedulerInterface(ABC):
    """Strategy interface for scheduling algorithms."""

    @abstractmethod
    def schedule(self, job: Job, available_nodes: list[Node]) -> Optional[list[str]]:
        """Attempt to find nodes that can run the job.

        Returns a list of node IDs if sufficient resources found, None otherwise.
        """

    @abstractmethod
    def should_evict(self, queued_job: Job, running_job: Job) -> bool:
        """Determine if running_job should be evicted to make room for queued_job."""
