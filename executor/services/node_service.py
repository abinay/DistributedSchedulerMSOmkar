from __future__ import annotations

import logging
from typing import Optional, Protocol

from common.exceptions import InsufficientResourcesError, NodeNotFoundError
from common.models.node import Node, NodeResources, NodeStatus
from executor.repositories.node_repository import InMemoryNodeRepository

logger = logging.getLogger(__name__)


class ExecutionServiceProtocol(Protocol):
    """Minimal protocol so NodeService doesn't depend on the concrete ExecutionService."""

    def start_job(self, job_id: str, run_time_in_seconds: float) -> None: ...
    def cancel_job(self, job_id: str) -> None: ...


class _NullExecutionService:
    """No-op execution service used when simulation is disabled (e.g. in tests)."""

    def start_job(self, job_id: str, run_time_in_seconds: float) -> None:
        pass

    def cancel_job(self, job_id: str) -> None:
        pass


class NodeService:
    """Manages compute node lifecycle: registration, allocation, release."""

    def __init__(
        self,
        repo: InMemoryNodeRepository,
        execution_service: ExecutionServiceProtocol | None = None,
    ) -> None:
        self._repo = repo
        self._execution = execution_service or _NullExecutionService()

    def register_node(self, total_gpus: int, total_memory_mb: int) -> Node:
        node = Node(
            resources=NodeResources(
                total_gpus=total_gpus,
                total_memory_mb=total_memory_mb,
                available_gpus=total_gpus,
                available_memory_mb=total_memory_mb,
            ),
        )
        self._repo.add(node)
        logger.info("Registered node %s (gpus=%d, memory=%d MB)", node.id, total_gpus, total_memory_mb)
        return node

    def get_available_nodes(self) -> list[Node]:
        return self._repo.get_available()

    def get_node(self, node_id: str) -> Optional[Node]:
        return self._repo.get(node_id)

    def get_all_nodes(self) -> list[Node]:
        return self._repo.get_all()

    def allocate(
        self,
        node_id: str,
        gpus: int,
        memory_mb: int,
        job_id: str,
        run_time_in_seconds: float = 10.0,
    ) -> bool:
        node = self._repo.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)

        if not node.can_fit(gpus, memory_mb):
            raise InsufficientResourcesError(
                f"Node {node_id} cannot fit gpus={gpus}, memory={memory_mb}. "
                f"Available: gpus={node.resources.available_gpus}, "
                f"memory={node.resources.available_memory_mb}"
            )

        node.allocate(gpus, memory_mb)
        node.current_job_id = job_id
        if node.resources.available_gpus == 0:
            node.status = NodeStatus.BUSY
        self._repo.update(node)
        logger.info("Allocated node %s to job %s (gpus=%d, mem=%d)", node_id, job_id, gpus, memory_mb)

        self._execution.start_job(job_id, run_time_in_seconds)
        return True

    def release(self, node_id: str, job_id: str) -> bool:
        node = self._repo.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)

        if node.current_job_id != job_id:
            return False

        self._execution.cancel_job(job_id)

        gpus_used = node.resources.total_gpus - node.resources.available_gpus
        memory_used = node.resources.total_memory_mb - node.resources.available_memory_mb
        node.release(gpus_used, memory_used)
        node.current_job_id = None
        node.status = NodeStatus.AVAILABLE
        self._repo.update(node)
        logger.info("Released node %s from job %s", node_id, job_id)
        return True
