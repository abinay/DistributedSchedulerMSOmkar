"""Tests for ExecutionService worker thread management."""

from __future__ import annotations

import time
from unittest.mock import patch, MagicMock

import pytest

from executor.services.execution_service import ExecutionService


class TestExecutionServiceWorkerLifecycle:
    def test_worker_completes_and_calls_back(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            mock_req.post.return_value = MagicMock(status_code=200)
            svc = ExecutionService("http://fake:5000")
            svc.start_job("j1", run_time_in_seconds=0.1)

            time.sleep(0.4)

            mock_req.post.assert_called_once()
            url_arg = mock_req.post.call_args[0][0]
            assert "j1" in url_arg
            assert "/complete" in url_arg

    def test_callback_sends_empty_payload_on_success(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            mock_req.post.return_value = MagicMock(status_code=200)
            svc = ExecutionService("http://fake:5000")
            svc.start_job("j1", run_time_in_seconds=0.1)

            time.sleep(0.4)

            payload = mock_req.post.call_args[1]["json"]
            assert payload == {}

    def test_cancelled_worker_does_not_call_back(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            svc = ExecutionService("http://fake:5000")
            svc.start_job("j1", run_time_in_seconds=60)

            time.sleep(0.05)
            svc.cancel_job("j1")
            time.sleep(0.2)

            mock_req.post.assert_not_called()

    def test_cancel_nonexistent_is_noop(self):
        svc = ExecutionService("http://fake:5000")
        svc.cancel_job("nonexistent")

    def test_active_worker_count_increases(self):
        svc = ExecutionService("http://fake:5000")
        assert svc.active_worker_count() == 0

        svc.start_job("j1", run_time_in_seconds=60)
        assert svc.active_worker_count() == 1

        svc.start_job("j2", run_time_in_seconds=60)
        assert svc.active_worker_count() == 2

        svc.cancel_job("j1")
        svc.cancel_job("j2")
        time.sleep(0.1)
        assert svc.active_worker_count() == 0

    def test_worker_count_decreases_after_completion(self):
        with patch("executor.services.execution_service.requests"):
            svc = ExecutionService("http://fake:5000")
            svc.start_job("j1", run_time_in_seconds=0.1)
            assert svc.active_worker_count() == 1

            time.sleep(0.4)
            assert svc.active_worker_count() == 0

    def test_multiple_workers_run_concurrently(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            mock_req.post.return_value = MagicMock(status_code=200)
            svc = ExecutionService("http://fake:5000")

            svc.start_job("j1", run_time_in_seconds=0.1)
            svc.start_job("j2", run_time_in_seconds=0.1)
            svc.start_job("j3", run_time_in_seconds=0.1)

            assert svc.active_worker_count() == 3

            time.sleep(0.5)

            assert svc.active_worker_count() == 0
            assert mock_req.post.call_count == 3

    def test_cancel_during_execution(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            svc = ExecutionService("http://fake:5000")
            svc.start_job("j1", run_time_in_seconds=10)

            time.sleep(0.05)
            assert svc.active_worker_count() == 1

            svc.cancel_job("j1")
            time.sleep(0.1)

            assert svc.active_worker_count() == 0
            mock_req.post.assert_not_called()

    def test_callback_failure_does_not_crash_worker(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            mock_req.post.side_effect = Exception("Connection refused")
            svc = ExecutionService("http://fake:5000")
            svc.start_job("j1", run_time_in_seconds=0.1)

            time.sleep(0.4)
            assert svc.active_worker_count() == 0

    def test_callback_url_is_correct(self):
        with patch("executor.services.execution_service.requests") as mock_req:
            mock_req.post.return_value = MagicMock(status_code=200)
            svc = ExecutionService("http://scheduler:5000/")
            svc.start_job("abc-123", run_time_in_seconds=0.1)

            time.sleep(0.4)

            url = mock_req.post.call_args[0][0]
            assert url == "http://scheduler:5000/api/v1/jobs/abc-123/complete"
