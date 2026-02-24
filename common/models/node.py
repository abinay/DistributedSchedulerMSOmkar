from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class NodeStatus(str, Enum):
    AVAILABLE = "available"
    BUSY = "busy"
    OFFLINE = "offline"


@dataclass
class NodeResources:
    total_gpus: int
    total_memory_mb: int
    available_gpus: int
    available_memory_mb: int

    def __post_init__(self) -> None:
        if self.total_gpus < 0 or self.total_memory_mb < 0:
            raise ValueError("Total resources must be non-negative")


@dataclass
class Node:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: NodeStatus = NodeStatus.AVAILABLE
    resources: NodeResources = field(
        default_factory=lambda: NodeResources(
            total_gpus=8,
            total_memory_mb=65536,
            available_gpus=8,
            available_memory_mb=65536,
        )
    )
    current_job_id: Optional[str] = None

    def can_fit(self, gpus: int, memory_mb: int) -> bool:
        return (
            self.status != NodeStatus.OFFLINE
            and self.resources.available_gpus >= gpus
            and self.resources.available_memory_mb >= memory_mb
        )

    def allocate(self, gpus: int, memory_mb: int) -> None:
        if not self.can_fit(gpus, memory_mb):
            raise ValueError(
                f"Node {self.id} cannot fit gpus={gpus}, memory={memory_mb}. "
                f"Available: gpus={self.resources.available_gpus}, "
                f"memory={self.resources.available_memory_mb}"
            )
        self.resources.available_gpus -= gpus
        self.resources.available_memory_mb -= memory_mb

    def release(self, gpus: int, memory_mb: int) -> None:
        self.resources.available_gpus = min(
            self.resources.total_gpus,
            self.resources.available_gpus + gpus,
        )
        self.resources.available_memory_mb = min(
            self.resources.total_memory_mb,
            self.resources.available_memory_mb + memory_mb,
        )
