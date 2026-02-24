from __future__ import annotations

import logging
import threading
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class WorkerHandle:
    """Represents a running worker thread with cancellation support."""

    __slots__ = ("job_id", "thread", "stop_event")

    def __init__(self, job_id: str, thread: threading.Thread, stop_event: threading.Event):
        self.job_id = job_id
        self.thread = thread
        self.stop_event = stop_event

    def cancel(self) -> None:
        self.stop_event.set()


class ExecutionService:
    """Manages worker threads that simulate job execution.

    Each allocated job spawns a daemon thread that sleeps for the configured
    duration (interruptible via threading.Event), then calls back to the
    scheduler's completion endpoint.
    """

    def __init__(self, scheduler_callback_url: str) -> None:
        self._callback_url = scheduler_callback_url.rstrip("/")
        self._workers: dict[str, WorkerHandle] = {}
        self._lock = threading.Lock()

    def start_job(self, job_id: str, run_time_in_seconds: float) -> None:
        stop_event = threading.Event()
        thread = threading.Thread(
            target=self._run_worker,
            args=(job_id, run_time_in_seconds, stop_event),
            name=f"worker-{job_id[:8]}",
            daemon=True,
        )
        with self._lock:
            self._workers[job_id] = WorkerHandle(job_id, thread, stop_event)
        thread.start()
        logger.info("Worker started for job %s (duration=%.1fs)", job_id, run_time_in_seconds)

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            handle = self._workers.pop(job_id, None)
        if handle is not None:
            handle.cancel()
            logger.info("Worker cancelled for job %s", job_id)

    def active_worker_count(self) -> int:
        with self._lock:
            return len(self._workers)

    def _run_worker(
        self, job_id: str, duration: float, stop_event: threading.Event
    ) -> None:
        cancelled = stop_event.wait(timeout=duration)

        with self._lock:
            self._workers.pop(job_id, None)

        if cancelled:
            logger.info("Job %s worker was interrupted (cancelled/evicted)", job_id)
            return

        logger.info("Job %s finished after %.1fs, notifying scheduler", job_id, duration)
        self._notify_completion(job_id, error=None)

    def _notify_completion(self, job_id: str, error: Optional[str]) -> None:
        url = f"{self._callback_url}/api/v1/jobs/{job_id}/complete"
        payload: dict = {}
        if error:
            payload["error"] = error
        try:
            requests.post(url, json=payload, timeout=5)
        except Exception:
            logger.exception("Failed to notify scheduler of job %s completion", job_id)
