from __future__ import annotations

from typing import Optional

from common.interfaces.scheduler_interface import SchedulerInterface
from common.models.job import Job
from common.models.node import Node


class PriorityFirstFitScheduler(SchedulerInterface):
    """Assigns a job to the first N nodes that satisfy its per-node resource requirements.

    For multi-node jobs, finds `num_nodes` distinct nodes each with sufficient GPUs and memory.
    """

    def schedule(self, job: Job, available_nodes: list[Node]) -> Optional[list[str]]:
        gpus_per_node = job.config.gpus_required
        memory_per_node = job.config.memory_mb
        needed = job.config.num_nodes

        fitting: list[str] = []
        for node in available_nodes:
            if node.can_fit(gpus_per_node, memory_per_node):
                fitting.append(node.id)
                if len(fitting) == needed:
                    return fitting

        return None

    def should_evict(self, queued_job: Job, running_job: Job) -> bool:
        return queued_job.config.priority.value > running_job.config.priority.value
