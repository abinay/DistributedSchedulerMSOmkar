from __future__ import annotations

import threading
from typing import Optional

from common.models.node import Node, NodeStatus


class InMemoryNodeRepository:
    """Thread-safe in-memory node store with a secondary index for available nodes."""

    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._available_ids: set[str] = set()
        self._lock = threading.RLock()

    def add(self, node: Node) -> Node:
        with self._lock:
            self._nodes[node.id] = node
            if node.status != NodeStatus.OFFLINE:
                self._available_ids.add(node.id)
            return node

    def get(self, node_id: str) -> Optional[Node]:
        with self._lock:
            return self._nodes.get(node_id)

    def get_all(self) -> list[Node]:
        with self._lock:
            return list(self._nodes.values())

    def get_available(self) -> list[Node]:
        with self._lock:
            return [self._nodes[nid] for nid in self._available_ids]

    def update(self, node: Node) -> None:
        with self._lock:
            self._nodes[node.id] = node
            if node.status == NodeStatus.OFFLINE:
                self._available_ids.discard(node.id)
            else:
                self._available_ids.add(node.id)

    def delete(self, node_id: str) -> bool:
        with self._lock:
            node = self._nodes.pop(node_id, None)
            if node is None:
                return False
            self._available_ids.discard(node_id)
            return True

    def count(self) -> int:
        with self._lock:
            return len(self._nodes)
