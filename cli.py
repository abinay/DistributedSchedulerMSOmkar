#!/usr/bin/env python3
"""CLI utility for the Distributed AI Job Scheduler.

Usage:
    python3 cli.py start-executor [--port 5001] [--scheduler-url http://localhost:5000] [--nodes 2] [--gpus 8] [--memory 65536]
    python3 cli.py start-scheduler [--port 5000] [--executor-url http://localhost:5001]
    python3 cli.py submit --name <name> [--gpus 4] [--memory 16384] [--priority 2] [--runtime 30] [--num-nodes 1]
    python3 cli.py status [<job_id>] [--filter <status>]
    python3 cli.py cancel <job_id>
    python3 cli.py nodes [--executor-url http://localhost:5001]
    python3 cli.py register-node [--gpus 8] [--memory 65536] [--executor-url http://localhost:5001]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Optional

import requests

SCHEDULER_URL = "http://localhost:5000"
EXECUTOR_URL = "http://localhost:5001"

PRIORITY_NAMES = {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}
PRIORITY_FROM_NAME = {v.lower(): k for k, v in PRIORITY_NAMES.items()}


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_json(data: dict | list) -> None:
    print(json.dumps(data, indent=2))


def _print_job_table(jobs: list[dict]) -> None:
    if not jobs:
        print("No jobs found.")
        return

    hdr = f"{'ID':<38} {'Name':<22} {'Status':<12} {'Priority':<10} {'GPUs':<6} {'Mem(MB)':<9} {'Nodes':<7} {'Runtime(s)':<10}"
    print(hdr)
    print("-" * len(hdr))
    for j in jobs:
        prio = PRIORITY_NAMES.get(j["priority"], str(j["priority"]))
        print(
            f"{j['id']:<38} {j['name']:<22} {j['status']:<12} "
            f"{prio:<10} {j['gpus_required']:<6} {j['memory_mb']:<9} "
            f"{j['num_nodes']:<7} {j['run_time_in_seconds']:<10}"
        )


def _print_node_table(nodes: list[dict]) -> None:
    if not nodes:
        print("No nodes registered.")
        return

    hdr = f"{'ID':<38} {'Status':<12} {'GPUs(avail/total)':<20} {'Memory MB(avail/total)':<24} {'Job ID':<38}"
    print(hdr)
    print("-" * len(hdr))
    for n in nodes:
        gpus = f"{n['available_gpus']}/{n['total_gpus']}"
        mem = f"{n['available_memory_mb']}/{n['total_memory_mb']}"
        job = n.get("current_job_id") or "-"
        print(f"{n['id']:<38} {n['status']:<12} {gpus:<20} {mem:<24} {job:<38}")


def _print_job_detail(j: dict) -> None:
    prio = PRIORITY_NAMES.get(j["priority"], str(j["priority"]))
    print(f"  ID:           {j['id']}")
    print(f"  Name:         {j['name']}")
    print(f"  Status:       {j['status']}")
    print(f"  Priority:     {prio}")
    print(f"  GPUs:         {j['gpus_required']}")
    print(f"  Memory (MB):  {j['memory_mb']}")
    print(f"  Num Nodes:    {j['num_nodes']}")
    print(f"  Runtime (s):  {j['run_time_in_seconds']}")
    print(f"  Nodes:        {', '.join(j['assigned_node_ids']) or '-'}")
    print(f"  Created:      {j['created_at']}")
    print(f"  Started:      {j['started_at'] or '-'}")
    print(f"  Completed:    {j['completed_at'] or '-'}")
    if j.get("error"):
        print(f"  Error:        {j['error']}")


def _api_error(resp: requests.Response) -> None:
    try:
        body = resp.json()
        msg = body.get("error", resp.text)
    except Exception:
        msg = resp.text
    print(f"Error ({resp.status_code}): {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_start_executor(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    from executor.app import create_executor_app
    from executor.config import ExecutorConfig

    config = ExecutorConfig(scheduler_callback_url=args.scheduler_url)
    app = create_executor_app(config)

    node_service = app.extensions["node_service"]
    for i in range(args.nodes):
        node = node_service.register_node(
            total_gpus=args.gpus, total_memory_mb=args.memory
        )
        print(f"Registered node {i + 1}/{args.nodes}: {node.id}  "
              f"(gpus={args.gpus}, memory={args.memory} MB)")

    print(f"\nExecutor starting on port {args.port}  "
          f"(callback → {args.scheduler_url})")
    print(f"  {args.nodes} node(s) pre-registered\n")
    app.run(host="0.0.0.0", port=args.port, debug=False)


def cmd_start_scheduler(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    from scheduler.app import create_scheduler_app
    from scheduler.config import SchedulerConfig

    config = SchedulerConfig(executor_base_url=args.executor_url)
    app = create_scheduler_app(config)

    print(f"Scheduler starting on port {args.port}  "
          f"(executor → {args.executor_url})\n")
    app.run(host="0.0.0.0", port=args.port, debug=False)


def cmd_submit(args: argparse.Namespace) -> None:
    priority = args.priority
    if isinstance(priority, str) and priority.lower() in PRIORITY_FROM_NAME:
        priority = PRIORITY_FROM_NAME[priority.lower()]
    else:
        priority = int(priority)

    payload = {
        "name": args.name,
        "config": {
            "gpus_required": args.gpus,
            "memory_mb": args.memory,
            "priority": priority,
            "num_nodes": args.num_nodes,
            "run_time_in_seconds": args.runtime,
        },
    }

    try:
        resp = requests.post(
            f"{args.scheduler_url}/api/v1/jobs",
            json=payload,
            timeout=10,
        )
    except requests.ConnectionError:
        print(f"Error: Cannot connect to scheduler at {args.scheduler_url}", file=sys.stderr)
        sys.exit(1)

    if resp.status_code != 201:
        _api_error(resp)

    job = resp.json()
    prio = PRIORITY_NAMES.get(job["priority"], str(job["priority"]))
    print(f"Job submitted successfully!")
    print(f"  ID:       {job['id']}")
    print(f"  Name:     {job['name']}")
    print(f"  Status:   {job['status']}")
    print(f"  Priority: {prio}")


def cmd_status(args: argparse.Namespace) -> None:
    base = args.scheduler_url

    try:
        if args.job_id:
            resp = requests.get(f"{base}/api/v1/jobs/{args.job_id}", timeout=10)
            if resp.status_code == 404:
                print(f"Job not found: {args.job_id}", file=sys.stderr)
                sys.exit(1)
            if resp.status_code != 200:
                _api_error(resp)
            _print_job_detail(resp.json())
        else:
            url = f"{base}/api/v1/jobs"
            if args.filter:
                url += f"?status={args.filter}"
            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                _api_error(resp)
            _print_job_table(resp.json())
    except requests.ConnectionError:
        print(f"Error: Cannot connect to scheduler at {base}", file=sys.stderr)
        sys.exit(1)


def cmd_cancel(args: argparse.Namespace) -> None:
    try:
        resp = requests.post(
            f"{args.scheduler_url}/api/v1/jobs/{args.job_id}/cancel",
            timeout=10,
        )
    except requests.ConnectionError:
        print(f"Error: Cannot connect to scheduler at {args.scheduler_url}", file=sys.stderr)
        sys.exit(1)

    if resp.status_code == 404:
        print(f"Job not found: {args.job_id}", file=sys.stderr)
        sys.exit(1)
    if resp.status_code != 200:
        _api_error(resp)

    job = resp.json()
    print(f"Job {job['id']} → {job['status']}")


def cmd_nodes(args: argparse.Namespace) -> None:
    try:
        resp = requests.get(f"{args.executor_url}/api/v1/nodes", timeout=10)
    except requests.ConnectionError:
        print(f"Error: Cannot connect to executor at {args.executor_url}", file=sys.stderr)
        sys.exit(1)

    if resp.status_code != 200:
        _api_error(resp)
    _print_node_table(resp.json())


def cmd_register_node(args: argparse.Namespace) -> None:
    payload = {"total_gpus": args.gpus, "total_memory_mb": args.memory}
    try:
        resp = requests.post(
            f"{args.executor_url}/api/v1/nodes",
            json=payload,
            timeout=10,
        )
    except requests.ConnectionError:
        print(f"Error: Cannot connect to executor at {args.executor_url}", file=sys.stderr)
        sys.exit(1)

    if resp.status_code != 201:
        _api_error(resp)

    node = resp.json()
    print(f"Node registered: {node['id']}  "
          f"(gpus={node['total_gpus']}, memory={node['total_memory_mb']} MB)")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Distributed AI Job Scheduler — CLI utility",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- start-executor ---
    p_exec = sub.add_parser("start-executor", help="Start the Executor service")
    p_exec.add_argument("--port", type=int, default=5001, help="Port (default: 5001)")
    p_exec.add_argument("--scheduler-url", default=SCHEDULER_URL, help="Scheduler callback URL")
    p_exec.add_argument("--nodes", type=int, default=2, help="Number of nodes to pre-register (default: 2)")
    p_exec.add_argument("--gpus", type=int, default=8, help="GPUs per node (default: 8)")
    p_exec.add_argument("--memory", type=int, default=65536, help="Memory MB per node (default: 65536)")

    # --- start-scheduler ---
    p_sched = sub.add_parser("start-scheduler", help="Start the Scheduler service")
    p_sched.add_argument("--port", type=int, default=5000, help="Port (default: 5000)")
    p_sched.add_argument("--executor-url", default=EXECUTOR_URL, help="Executor base URL")

    # --- submit ---
    p_sub = sub.add_parser("submit", help="Submit a job")
    p_sub.add_argument("--name", required=True, help="Job name")
    p_sub.add_argument("--gpus", type=int, default=1, help="GPUs required per node (default: 1)")
    p_sub.add_argument("--memory", type=int, default=1024, help="Memory MB per node (default: 1024)")
    p_sub.add_argument("--priority", default="medium", help="Priority: low/medium/high/critical or 0-3 (default: medium)")
    p_sub.add_argument("--runtime", type=float, default=10.0, help="Simulated run time in seconds (default: 10)")
    p_sub.add_argument("--num-nodes", type=int, default=1, help="Number of nodes required (default: 1)")
    p_sub.add_argument("--scheduler-url", default=SCHEDULER_URL, help="Scheduler URL")

    # --- status ---
    p_stat = sub.add_parser("status", help="Show job status")
    p_stat.add_argument("job_id", nargs="?", default=None, help="Job ID (omit to list all)")
    p_stat.add_argument("--filter", default=None, help="Filter by status: pending/queued/running/completed/failed/cancelled/evicted")
    p_stat.add_argument("--scheduler-url", default=SCHEDULER_URL, help="Scheduler URL")

    # --- cancel ---
    p_cancel = sub.add_parser("cancel", help="Cancel a job")
    p_cancel.add_argument("job_id", help="Job ID to cancel")
    p_cancel.add_argument("--scheduler-url", default=SCHEDULER_URL, help="Scheduler URL")

    # --- nodes ---
    p_nodes = sub.add_parser("nodes", help="List compute nodes")
    p_nodes.add_argument("--executor-url", default=EXECUTOR_URL, help="Executor URL")

    # --- register-node ---
    p_reg = sub.add_parser("register-node", help="Register a new compute node")
    p_reg.add_argument("--gpus", type=int, default=8, help="Total GPUs (default: 8)")
    p_reg.add_argument("--memory", type=int, default=65536, help="Total memory MB (default: 65536)")
    p_reg.add_argument("--executor-url", default=EXECUTOR_URL, help="Executor URL")

    return parser


DISPATCH = {
    "start-executor": cmd_start_executor,
    "start-scheduler": cmd_start_scheduler,
    "submit": cmd_submit,
    "status": cmd_status,
    "cancel": cmd_cancel,
    "nodes": cmd_nodes,
    "register-node": cmd_register_node,
}


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    DISPATCH[args.command](args)


if __name__ == "__main__":
    main()
