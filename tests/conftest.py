"""Shared test fixtures and helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from common.models.job import Job, JobConfig, JobStatus, Priority
from common.models.node import Node, NodeResources, NodeStatus
from executor.repositories.node_repository import InMemoryNodeRepository
from executor.services.node_service import NodeService
from scheduler.clients.executor_client import ExecutorClient
from scheduler.repositories.job_repository import InMemoryJobRepository
from scheduler.repositories.queue_repository import InMemoryPriorityQueue
from scheduler.services.eviction_service import EvictionService
from scheduler.services.job_service import JobService
from scheduler.services.scheduling_service import PriorityFirstFitScheduler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_job(
    name: str = "test-job",
    gpus: int = 1,
    memory: int = 1024,
    priority: Priority = Priority.MEDIUM,
    num_nodes: int = 1,
    status: JobStatus = JobStatus.PENDING,
) -> Job:
    job = Job(
        name=name,
        config=JobConfig(
            gpus_required=gpus,
            memory_mb=memory,
            priority=priority,
            num_nodes=num_nodes,
        ),
    )
    job.status = status
    return job


def make_node(
    node_id: str = "node-1",
    gpus: int = 8,
    memory: int = 65536,
    available_gpus: int | None = None,
    available_memory: int | None = None,
    status: NodeStatus = NodeStatus.AVAILABLE,
) -> Node:
    return Node(
        id=node_id,
        status=status,
        resources=NodeResources(
            total_gpus=gpus,
            total_memory_mb=memory,
            available_gpus=available_gpus if available_gpus is not None else gpus,
            available_memory_mb=available_memory if available_memory is not None else memory,
        ),
    )


# ---------------------------------------------------------------------------
# Fixtures — Scheduler side
# ---------------------------------------------------------------------------

@pytest.fixture
def job_repo() -> InMemoryJobRepository:
    return InMemoryJobRepository()


@pytest.fixture
def job_queue() -> InMemoryPriorityQueue:
    return InMemoryPriorityQueue()


@pytest.fixture
def scheduler() -> PriorityFirstFitScheduler:
    return PriorityFirstFitScheduler()


@pytest.fixture
def mock_executor_client() -> MagicMock:
    client = MagicMock(spec=ExecutorClient)
    client.get_available_nodes.return_value = []
    client.assign_job.return_value = True
    client.release_job.return_value = True
    return client


@pytest.fixture
def eviction_service(
    scheduler: PriorityFirstFitScheduler,
    job_repo: InMemoryJobRepository,
    mock_executor_client: MagicMock,
) -> EvictionService:
    return EvictionService(scheduler, job_repo, mock_executor_client)


@pytest.fixture
def job_service(
    job_repo: InMemoryJobRepository,
    job_queue: InMemoryPriorityQueue,
    scheduler: PriorityFirstFitScheduler,
    eviction_service: EvictionService,
    mock_executor_client: MagicMock,
) -> JobService:
    return JobService(
        job_repo, job_queue, scheduler, eviction_service, mock_executor_client,
    )


# ---------------------------------------------------------------------------
# Fixtures — Executor side
# ---------------------------------------------------------------------------

@pytest.fixture
def node_repo() -> InMemoryNodeRepository:
    return InMemoryNodeRepository()


@pytest.fixture
def node_service(node_repo: InMemoryNodeRepository) -> NodeService:
    return NodeService(node_repo)  # uses _NullExecutionService by default
