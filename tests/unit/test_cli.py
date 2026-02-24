"""Unit tests for the CLI argument parser and dispatch logic."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from cli import (
    DISPATCH,
    PRIORITY_FROM_NAME,
    _print_job_detail,
    _print_job_table,
    _print_node_table,
    build_parser,
)


# ---------------------------------------------------------------------------
# Parser tests
# ---------------------------------------------------------------------------

class TestParser:
    @pytest.fixture()
    def parser(self):
        return build_parser()

    def test_submit_defaults(self, parser):
        args = parser.parse_args(["submit", "--name", "test-job"])
        assert args.command == "submit"
        assert args.name == "test-job"
        assert args.gpus == 1
        assert args.memory == 1024
        assert args.priority == "medium"
        assert args.runtime == 10.0
        assert args.num_nodes == 1

    def test_submit_all_flags(self, parser):
        args = parser.parse_args([
            "submit", "--name", "big-job",
            "--gpus", "4", "--memory", "32768",
            "--priority", "critical", "--runtime", "60",
            "--num-nodes", "2",
        ])
        assert args.gpus == 4
        assert args.memory == 32768
        assert args.priority == "critical"
        assert args.runtime == 60.0
        assert args.num_nodes == 2

    def test_status_no_args(self, parser):
        args = parser.parse_args(["status"])
        assert args.command == "status"
        assert args.job_id is None
        assert args.filter is None

    def test_status_with_id(self, parser):
        args = parser.parse_args(["status", "abc-123"])
        assert args.job_id == "abc-123"

    def test_status_with_filter(self, parser):
        args = parser.parse_args(["status", "--filter", "running"])
        assert args.filter == "running"

    def test_cancel(self, parser):
        args = parser.parse_args(["cancel", "job-xyz"])
        assert args.command == "cancel"
        assert args.job_id == "job-xyz"

    def test_nodes(self, parser):
        args = parser.parse_args(["nodes"])
        assert args.command == "nodes"

    def test_register_node_defaults(self, parser):
        args = parser.parse_args(["register-node"])
        assert args.gpus == 8
        assert args.memory == 65536

    def test_start_executor_defaults(self, parser):
        args = parser.parse_args(["start-executor"])
        assert args.port == 5001
        assert args.nodes == 2
        assert args.gpus == 8
        assert args.memory == 65536

    def test_start_scheduler_defaults(self, parser):
        args = parser.parse_args(["start-scheduler"])
        assert args.port == 5000

    def test_missing_command(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args([])


# ---------------------------------------------------------------------------
# Priority name mapping
# ---------------------------------------------------------------------------

class TestPriorityMapping:
    def test_all_names(self):
        assert PRIORITY_FROM_NAME["low"] == 0
        assert PRIORITY_FROM_NAME["medium"] == 1
        assert PRIORITY_FROM_NAME["high"] == 2
        assert PRIORITY_FROM_NAME["critical"] == 3


# ---------------------------------------------------------------------------
# Output formatters (no network calls)
# ---------------------------------------------------------------------------

class TestFormatters:
    def test_print_job_table_empty(self, capsys):
        _print_job_table([])
        assert "No jobs found" in capsys.readouterr().out

    def test_print_job_table(self, capsys):
        jobs = [
            {
                "id": "abc-123",
                "name": "train",
                "status": "RUNNING",
                "priority": 2,
                "gpus_required": 4,
                "memory_mb": 8192,
                "num_nodes": 1,
                "run_time_in_seconds": 30.0,
            }
        ]
        _print_job_table(jobs)
        out = capsys.readouterr().out
        assert "abc-123" in out
        assert "train" in out
        assert "HIGH" in out

    def test_print_node_table_empty(self, capsys):
        _print_node_table([])
        assert "No nodes" in capsys.readouterr().out

    def test_print_node_table(self, capsys):
        nodes = [
            {
                "id": "node-1",
                "status": "AVAILABLE",
                "total_gpus": 8,
                "available_gpus": 4,
                "total_memory_mb": 65536,
                "available_memory_mb": 32768,
                "current_job_id": "job-abc",
            }
        ]
        _print_node_table(nodes)
        out = capsys.readouterr().out
        assert "node-1" in out
        assert "4/8" in out
        assert "32768/65536" in out

    def test_print_job_detail(self, capsys):
        job = {
            "id": "j-1",
            "name": "my-job",
            "status": "COMPLETED",
            "priority": 3,
            "gpus_required": 2,
            "memory_mb": 4096,
            "num_nodes": 1,
            "run_time_in_seconds": 15.0,
            "assigned_node_ids": ["n-1"],
            "created_at": "2025-01-01T00:00:00+00:00",
            "started_at": "2025-01-01T00:00:01+00:00",
            "completed_at": "2025-01-01T00:00:16+00:00",
            "error": None,
        }
        _print_job_detail(job)
        out = capsys.readouterr().out
        assert "CRITICAL" in out
        assert "my-job" in out
        assert "n-1" in out


# ---------------------------------------------------------------------------
# Dispatch table completeness
# ---------------------------------------------------------------------------

class TestDispatch:
    def test_all_commands_have_handlers(self):
        parser = build_parser()
        expected = {
            "start-executor", "start-scheduler",
            "submit", "status", "cancel",
            "nodes", "register-node",
        }
        assert set(DISPATCH.keys()) == expected
