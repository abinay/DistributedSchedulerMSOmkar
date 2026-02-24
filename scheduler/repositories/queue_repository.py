from __future__ import annotations

import heapq
import threading
from typing import Optional

from common.interfaces.queue_interface import JobQueueInterface
from common.models.job import Job


class InMemoryPriorityQueue(JobQueueInterface):
    """Max-heap priority queue using negated priority + insertion counter for FIFO tiebreaking.

    Uses lazy deletion: remove() marks entries as stale in O(1), and pop/peek
    skip stale entries. A compaction step runs when stale entries exceed 2x live
    entries to bound worst-case overhead.
    """

    _COMPACTION_THRESHOLD_RATIO = 2
    _COMPACTION_THRESHOLD_MIN = 100

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str]] = []
        self._entry_map: dict[str, Job] = {}
        self._counter: int = 0
        self._lock = threading.Lock()

    def push(self, job: Job) -> None:
        with self._lock:
            entry = (-job.config.priority.value, self._counter, job.id)
            self._counter += 1
            heapq.heappush(self._heap, entry)
            self._entry_map[job.id] = job

    def pop(self) -> Optional[Job]:
        with self._lock:
            self._skip_stale()
            if not self._heap:
                return None
            _, _, job_id = heapq.heappop(self._heap)
            return self._entry_map.pop(job_id, None)

    def peek(self) -> Optional[Job]:
        with self._lock:
            self._skip_stale()
            if not self._heap:
                return None
            _, _, job_id = self._heap[0]
            return self._entry_map.get(job_id)

    def remove(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._entry_map.pop(job_id, None)
            if job is not None:
                self._compact_if_needed()
            return job

    def list_all(self) -> list[Job]:
        with self._lock:
            return sorted(
                self._entry_map.values(),
                key=lambda j: (-j.config.priority.value, j.created_at),
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._entry_map)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._entry_map) == 0

    def _skip_stale(self) -> None:
        while self._heap and self._heap[0][2] not in self._entry_map:
            heapq.heappop(self._heap)

    def _compact_if_needed(self) -> None:
        live = len(self._entry_map)
        stale = len(self._heap) - live
        if stale > max(
            self._COMPACTION_THRESHOLD_RATIO * live,
            self._COMPACTION_THRESHOLD_MIN,
        ):
            self._heap = [
                entry for entry in self._heap if entry[2] in self._entry_map
            ]
            heapq.heapify(self._heap)
