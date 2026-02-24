from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from common.models.node import Node


@dataclass(frozen=True)
class NodeResponse:
    id: str
    status: str
    total_gpus: int
    available_gpus: int
    total_memory_mb: int
    available_memory_mb: int
    current_job_id: Optional[str]

    @classmethod
    def from_node(cls, node: Node) -> NodeResponse:
        return cls(
            id=node.id,
            status=node.status.value,
            total_gpus=node.resources.total_gpus,
            available_gpus=node.resources.available_gpus,
            total_memory_mb=node.resources.total_memory_mb,
            available_memory_mb=node.resources.available_memory_mb,
            current_job_id=node.current_job_id,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "total_gpus": self.total_gpus,
            "available_gpus": self.available_gpus,
            "total_memory_mb": self.total_memory_mb,
            "available_memory_mb": self.available_memory_mb,
            "current_job_id": self.current_job_id,
        }
