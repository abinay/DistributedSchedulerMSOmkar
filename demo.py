#!/usr/bin/env python3
"""
=============================================================================
  DEMO: Distributed AI Job Scheduler — Full Use-Case Walkthrough
=============================================================================

This script starts both services, registers a compute node, and walks
through three key scenarios with narrated, human-readable output:

  1. Job Execution    — submit a job → runs on a node → auto-completes
  2. Job Cancellation — submit a job → manually cancel while running
  3. Priority Eviction — low-priority job occupies node → critical job
                         arrives → low-priority job is evicted

Prerequisites:
  pip install -r requirements.txt

Usage:
  python3 demo.py
"""

from __future__ import annotations

import atexit
import signal
import subprocess
import sys
import time

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCHEDULER_URL = "http://localhost:5000"
EXECUTOR_URL = "http://localhost:5001"
NODE_GPUS = 8
NODE_MEMORY_MB = 65536
LINE_WIDTH = 78

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def banner(title: str) -> None:
    print()
    print("=" * LINE_WIDTH)
    print(f"  {title}")
    print("=" * LINE_WIDTH)


def section(title: str) -> None:
    print()
    print(f"--- {title} {'-' * max(0, LINE_WIDTH - len(title) - 5)}")


def step(msg: str) -> None:
    print(f"\n  >> {msg}")


def info(msg: str) -> None:
    print(f"     {msg}")


def wait_with_countdown(seconds: int, reason: str) -> None:
    print(f"\n     Waiting {seconds}s ({reason}) ", end="", flush=True)
    for i in range(seconds, 0, -1):
        print(f"{i}.. ", end="", flush=True)
        time.sleep(1)
    print("done!")


PRIORITY_NAMES = {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}


def show_job_summary(job: dict, indent: int = 5) -> None:
    pad = " " * indent
    prio = PRIORITY_NAMES.get(job["priority"], str(job["priority"]))
    print(f"{pad}ID       : {job['id']}")
    print(f"{pad}Name     : {job['name']}")
    print(f"{pad}Status   : {job['status']}")
    print(f"{pad}Priority : {prio}")
    print(f"{pad}GPUs     : {job['gpus_required']}  |  Memory: {job['memory_mb']} MB  |  Nodes: {job['num_nodes']}")
    print(f"{pad}Runtime  : {job['run_time_in_seconds']}s")
    if job.get("assigned_node_ids"):
        print(f"{pad}Node(s)  : {', '.join(job['assigned_node_ids'])}")


def show_node(node: dict, indent: int = 5) -> None:
    pad = " " * indent
    job = node.get("current_job_id") or "none"
    print(f"{pad}ID       : {node['id']}")
    print(f"{pad}Status   : {node['status']}")
    print(f"{pad}GPUs     : {node['available_gpus']}/{node['total_gpus']} available")
    print(f"{pad}Memory   : {node['available_memory_mb']}/{node['total_memory_mb']} MB available")
    print(f"{pad}Job      : {job}")


def show_all_jobs(label: str = "All Jobs") -> None:
    jobs = requests.get(f"{SCHEDULER_URL}/api/v1/jobs", timeout=5).json()
    if not jobs:
        info(f"{label}: (none)")
        return
    print()
    hdr = f"     {'Name':<20} {'Status':<12} {'Priority':<10} {'GPUs':<6} {'Runtime':<9} {'Node(s)'}"
    print(f"     {label}:")
    print(hdr)
    print(f"     {'-' * (len(hdr) - 5)}")
    for j in jobs:
        prio = PRIORITY_NAMES.get(j["priority"], str(j["priority"]))
        nodes = ", ".join(j["assigned_node_ids"]) if j["assigned_node_ids"] else "-"
        print(f"     {j['name']:<20} {j['status']:<12} {prio:<10} {j['gpus_required']:<6} {j['run_time_in_seconds']:<9} {nodes}")


def show_nodes(label: str = "Node State") -> None:
    nodes = requests.get(f"{EXECUTOR_URL}/api/v1/nodes", timeout=5).json()
    print()
    print(f"     {label}:")
    for n in nodes:
        job = n.get("current_job_id") or "none"
        print(f"     -> {n['id'][:12]}..  GPUs: {n['available_gpus']}/{n['total_gpus']}  "
              f"Mem: {n['available_memory_mb']}/{n['total_memory_mb']}  Job: {job[:12] + '..' if job != 'none' else 'none'}")


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def register_node(gpus: int, memory_mb: int) -> dict:
    resp = requests.post(
        f"{EXECUTOR_URL}/api/v1/nodes",
        json={"total_gpus": gpus, "total_memory_mb": memory_mb},
        timeout=5,
    )
    resp.raise_for_status()
    return resp.json()


def submit_job(name: str, gpus: int, memory_mb: int, priority: int,
               runtime: float, num_nodes: int = 1) -> dict:
    resp = requests.post(
        f"{SCHEDULER_URL}/api/v1/jobs",
        json={
            "name": name,
            "config": {
                "gpus_required": gpus,
                "memory_mb": memory_mb,
                "priority": priority,
                "num_nodes": num_nodes,
                "run_time_in_seconds": runtime,
            },
        },
        timeout=5,
    )
    resp.raise_for_status()
    return resp.json()


def get_job(job_id: str) -> dict:
    return requests.get(f"{SCHEDULER_URL}/api/v1/jobs/{job_id}", timeout=5).json()


def cancel_job(job_id: str) -> dict:
    return requests.post(f"{SCHEDULER_URL}/api/v1/jobs/{job_id}/cancel", timeout=5).json()


# ---------------------------------------------------------------------------
# Service lifecycle
# ---------------------------------------------------------------------------

_procs: list[subprocess.Popen] = []


def _start_service(label: str, cmd: list[str]) -> subprocess.Popen:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _procs.append(proc)
    return proc


def _cleanup() -> None:
    for p in _procs:
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            p.kill()


atexit.register(_cleanup)
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def wait_for_service(url: str, label: str, timeout: int = 15) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = requests.get(f"{url}/api/v1/health", timeout=2)
            if resp.status_code == 200:
                info(f"{label} is ready.")
                return
        except requests.ConnectionError:
            pass
        time.sleep(0.5)
    print(f"\nERROR: {label} did not start within {timeout}s", file=sys.stderr)
    sys.exit(1)


# ===========================================================================
# MAIN DEMO
# ===========================================================================

def main() -> None:
    banner("DISTRIBUTED AI JOB SCHEDULER — LIVE DEMO")
    print("""
  This demo walks through three core scheduling scenarios:

    1. JOB EXECUTION     — A job is scheduled, runs, and auto-completes.
    2. JOB CANCELLATION   — A running job is manually cancelled.
    3. PRIORITY EVICTION  — A critical job evicts a running low-priority job.

  Setup: 1 compute node  |  8 GPUs  |  64 GB memory
""")

    # --- Start services ---------------------------------------------------
    section("Starting Services")

    step("Starting Executor (port 5001) ...")
    _start_service("executor", [
        sys.executable, "run_executor.py",
    ])
    wait_for_service(EXECUTOR_URL, "Executor")

    step("Starting Scheduler (port 5000) ...")
    _start_service("scheduler", [
        sys.executable, "run_scheduler.py",
    ])
    wait_for_service(SCHEDULER_URL, "Scheduler")

    # --- Register node ----------------------------------------------------
    section("Registering Compute Node")

    step(f"Registering 1 node with {NODE_GPUS} GPUs and {NODE_MEMORY_MB} MB memory")
    node = register_node(NODE_GPUS, NODE_MEMORY_MB)
    show_node(node)

    # ======================================================================
    # SCENARIO 1: Job Execution (auto-complete)
    # ======================================================================
    banner("SCENARIO 1: JOB EXECUTION (Auto-Complete)")
    print("""
  Goal: Submit a short job → observe it running → wait for it to
        auto-complete after its configured runtime (5 seconds).

  What happens under the hood:
    1. Scheduler receives the job and places it in the priority queue.
    2. Scheduler finds a node with enough GPUs/memory and assigns the job.
    3. Executor spawns a worker thread that sleeps for 5s (simulated work).
    4. After 5s the worker calls back to the scheduler's /complete endpoint.
    5. Scheduler marks the job COMPLETED and frees the node's resources.
""")

    step("Submitting job: 'train-resnet' (4 GPUs, MEDIUM priority, 5s runtime)")
    job1 = submit_job("train-resnet", gpus=4, memory_mb=16384, priority=1, runtime=5)
    show_job_summary(job1)

    step("Checking immediate state (should be RUNNING — node has capacity):")
    job1 = get_job(job1["id"])
    info(f"Status: {job1['status']}")
    show_nodes()

    wait_with_countdown(6, "simulated execution")

    step("Checking state after runtime elapsed:")
    job1 = get_job(job1["id"])
    info(f"Status: {job1['status']}  (auto-completed by worker thread callback)")
    show_nodes()
    show_all_jobs("Summary after Scenario 1")

    # ======================================================================
    # SCENARIO 2: Job Cancellation
    # ======================================================================
    banner("SCENARIO 2: JOB CANCELLATION")
    print("""
  Goal: Submit a long-running job → cancel it while it's still running.

  What happens under the hood:
    1. Scheduler assigns the job to a node; executor spawns a worker thread.
    2. User sends a cancel request.
    3. Scheduler sets status to CANCELLED, tells executor to release the node.
    4. Executor signals the worker thread's stop_event → thread exits early.
    5. Node resources are freed and available for new jobs.
""")

    step("Submitting job: 'finetune-bert' (4 GPUs, HIGH priority, 120s runtime)")
    job2 = submit_job("finetune-bert", gpus=4, memory_mb=16384, priority=2, runtime=120)
    show_job_summary(job2)

    time.sleep(1)
    step("Job is running on the node:")
    job2 = get_job(job2["id"])
    info(f"Status: {job2['status']}")
    show_nodes()

    step("Cancelling the job now ...")
    job2 = cancel_job(job2["id"])
    info(f"Status: {job2['status']}")

    time.sleep(0.5)
    step("Node resources freed after cancellation:")
    show_nodes()
    show_all_jobs("Summary after Scenario 2")

    # ======================================================================
    # SCENARIO 3: Priority-based Eviction
    # ======================================================================
    banner("SCENARIO 3: PRIORITY-BASED EVICTION")
    print("""
  Goal: A low-priority job fills the only node. A critical job arrives
        and the scheduler evicts the low-priority job to make room.

  What happens under the hood:
    1. Low-priority job is submitted and occupies all 8 GPUs on the node.
    2. Critical job is submitted — no free nodes available.
    3. Scheduler's EvictionService scans running jobs by ascending priority.
       It finds the LOW job whose priority < CRITICAL, so it's a candidate.
    4. The LOW job is marked EVICTED; its node resources are released.
    5. Scheduler retries scheduling → the critical job now fits → RUNNING.
    6. Critical job completes after its runtime and auto-completes.
""")

    step("Submitting LOW-priority job: 'batch-inference' (8 GPUs, 120s runtime)")
    job3_low = submit_job("batch-inference", gpus=8, memory_mb=32768, priority=0, runtime=120)
    show_job_summary(job3_low)

    time.sleep(1)
    step("LOW job is running — node is fully occupied (0 GPUs free):")
    job3_low = get_job(job3_low["id"])
    info(f"Status: {job3_low['status']}")
    show_nodes()

    step("Submitting CRITICAL-priority job: 'train-gpt4' (8 GPUs, 5s runtime)")
    info("This should trigger eviction of 'batch-inference' ...")
    print()
    job3_crit = submit_job("train-gpt4", gpus=8, memory_mb=32768, priority=3, runtime=5)

    step("Checking what happened:")
    job3_low = get_job(job3_low["id"])
    job3_crit = get_job(job3_crit["id"])
    info(f"'batch-inference' (LOW)      → {job3_low['status']}  (evicted to free the node)")
    info(f"'train-gpt4'     (CRITICAL)  → {job3_crit['status']}  (now running on the freed node)")
    show_nodes()

    wait_with_countdown(6, "critical job running")

    step("After critical job finishes:")
    job3_crit = get_job(job3_crit["id"])
    info(f"'train-gpt4' (CRITICAL)  → {job3_crit['status']}")
    show_nodes()

    # ======================================================================
    # FINAL SUMMARY
    # ======================================================================
    banner("FINAL SUMMARY — ALL JOBS")
    jobs = requests.get(f"{SCHEDULER_URL}/api/v1/jobs", timeout=5).json()
    print()
    print(f"     {'#':<4} {'Name':<20} {'Status':<12} {'Priority':<10} {'GPUs':<6} {'Explanation'}")
    print(f"     {'-' * 72}")
    explanations = {
        "train-resnet":   "Ran for 5s, auto-completed by worker callback",
        "finetune-bert":  "Was running, then manually cancelled by user",
        "batch-inference": "Evicted to make room for a CRITICAL job",
        "train-gpt4":     "Triggered eviction of LOW job, ran and completed",
    }
    for i, j in enumerate(jobs, 1):
        prio = PRIORITY_NAMES.get(j["priority"], str(j["priority"]))
        expl = explanations.get(j["name"], "")
        print(f"     {i:<4} {j['name']:<20} {j['status']:<12} {prio:<10} {j['gpus_required']:<6} {expl}")

    print()
    print("=" * LINE_WIDTH)
    print("  DEMO COMPLETE — All three use cases demonstrated successfully.")
    print("=" * LINE_WIDTH)
    print()


if __name__ == "__main__":
    main()
