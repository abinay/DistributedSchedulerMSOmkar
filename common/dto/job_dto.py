from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from common.models.job import Job, JobConfig, Priority


@dataclass(frozen=True)
class JobSubmitRequest:
    name: str
    gpus_required: int = 1
    memory_mb: int = 1024
    priority: int = Priority.MEDIUM.value
    num_nodes: int = 1
    run_time_in_seconds: float = 10.0

    def to_config(self) -> JobConfig:
        return JobConfig(
            gpus_required=self.gpus_required,
            memory_mb=self.memory_mb,
            priority=Priority(self.priority),
            num_nodes=self.num_nodes,
            run_time_in_seconds=self.run_time_in_seconds,
        )

    @classmethod
    def from_dict(cls, data: dict) -> JobSubmitRequest:
        config = data.get("config", {})
        return cls(
            name=data["name"],
            gpus_required=config.get("gpus_required", 1),
            memory_mb=config.get("memory_mb", 1024),
            priority=config.get("priority", Priority.MEDIUM.value),
            num_nodes=config.get("num_nodes", 1),
            run_time_in_seconds=config.get("run_time_in_seconds", 10.0),
        )


@dataclass(frozen=True)
class JobResponse:
    id: str
    name: str
    status: str
    priority: int
    gpus_required: int
    memory_mb: int
    num_nodes: int
    run_time_in_seconds: float
    assigned_node_ids: list[str]
    created_at: str
    started_at: Optional[str]
    completed_at: Optional[str]
    error: Optional[str]

    @classmethod
    def from_job(cls, job: Job) -> JobResponse:
        return cls(
            id=job.id,
            name=job.name,
            status=job.status.value,
            priority=job.config.priority.value,
            gpus_required=job.config.gpus_required,
            memory_mb=job.config.memory_mb,
            num_nodes=job.config.num_nodes,
            run_time_in_seconds=job.config.run_time_in_seconds,
            assigned_node_ids=list(job.assigned_node_ids),
            created_at=job.created_at.isoformat(),
            started_at=job.started_at.isoformat() if job.started_at else None,
            completed_at=job.completed_at.isoformat() if job.completed_at else None,
            error=job.error,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "priority": self.priority,
            "gpus_required": self.gpus_required,
            "memory_mb": self.memory_mb,
            "num_nodes": self.num_nodes,
            "run_time_in_seconds": self.run_time_in_seconds,
            "assigned_node_ids": self.assigned_node_ids,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }
