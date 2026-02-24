from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EVICTED = "evicted"


class Priority(int, Enum):
    LOW = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class JobConfig:
    gpus_required: int = 1
    memory_mb: int = 1024
    priority: Priority = Priority.MEDIUM
    num_nodes: int = 1
    run_time_in_seconds: float = 10.0

    def __post_init__(self) -> None:
        if self.gpus_required < 1:
            raise ValueError("gpus_required must be >= 1")
        if self.memory_mb < 1:
            raise ValueError("memory_mb must be >= 1")
        if self.num_nodes < 1:
            raise ValueError("num_nodes must be >= 1")
        if self.run_time_in_seconds <= 0:
            raise ValueError("run_time_in_seconds must be > 0")
        if isinstance(self.priority, int) and not isinstance(self.priority, Priority):
            self.priority = Priority(self.priority)


TERMINAL_STATUSES = frozenset({
    JobStatus.COMPLETED,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
    JobStatus.EVICTED,
})


@dataclass
class Job:
    name: str
    config: JobConfig
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.PENDING
    assigned_node_ids: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def total_gpus_required(self) -> int:
        return self.config.gpus_required * self.config.num_nodes

    @property
    def total_memory_required(self) -> int:
        return self.config.memory_mb * self.config.num_nodes
