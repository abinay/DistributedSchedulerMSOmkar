from abc import ABC, abstractmethod
from typing import Optional

from common.models.node import Node


class NodeManagerInterface(ABC):
    """Interface for managing compute nodes."""

    @abstractmethod
    def get_available_nodes(self) -> list[Node]:
        """Return all non-offline nodes."""

    @abstractmethod
    def get_node(self, node_id: str) -> Optional[Node]:
        """Get a node by ID."""

    @abstractmethod
    def allocate_node(
        self, node_id: str, gpus: int, memory_mb: int, job_id: str
    ) -> bool:
        """Allocate resources on a node for a job. Returns True on success."""

    @abstractmethod
    def release_node(self, node_id: str, job_id: str) -> bool:
        """Release resources held by a job on a node. Returns True on success."""
