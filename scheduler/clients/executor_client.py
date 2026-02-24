from __future__ import annotations

import logging
from typing import Optional

import requests

from common.models.node import Node, NodeResources, NodeStatus

logger = logging.getLogger(__name__)


class ExecutorClient:
    """HTTP client for communicating with the Executor service."""

    def __init__(self, base_url: str, timeout: int = 5) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def get_available_nodes(self) -> list[Node]:
        try:
            resp = requests.get(
                f"{self._base_url}/api/v1/nodes",
                timeout=self._timeout,
            )
            resp.raise_for_status()
            return [self._to_node(n) for n in resp.json()]
        except requests.RequestException:
            logger.exception("Failed to fetch nodes from executor")
            return []

    def assign_job(
        self,
        node_id: str,
        job_id: str,
        gpus: int,
        memory_mb: int,
        run_time_in_seconds: float = 10.0,
    ) -> bool:
        try:
            resp = requests.post(
                f"{self._base_url}/api/v1/nodes/{node_id}/allocate",
                json={
                    "job_id": job_id,
                    "gpus": gpus,
                    "memory_mb": memory_mb,
                    "run_time_in_seconds": run_time_in_seconds,
                },
                timeout=self._timeout,
            )
            return resp.status_code == 200
        except requests.RequestException:
            logger.exception("Failed to assign job %s to node %s", job_id, node_id)
            return False

    def release_job(self, node_id: str, job_id: str) -> bool:
        try:
            resp = requests.post(
                f"{self._base_url}/api/v1/nodes/{node_id}/release",
                json={"job_id": job_id},
                timeout=self._timeout,
            )
            return resp.status_code == 200
        except requests.RequestException:
            logger.exception("Failed to release job %s from node %s", job_id, node_id)
            return False

    @staticmethod
    def _to_node(data: dict) -> Node:
        return Node(
            id=data["id"],
            status=NodeStatus(data["status"]),
            resources=NodeResources(
                total_gpus=data["total_gpus"],
                total_memory_mb=data["total_memory_mb"],
                available_gpus=data["available_gpus"],
                available_memory_mb=data["available_memory_mb"],
            ),
            current_job_id=data.get("current_job_id"),
        )
