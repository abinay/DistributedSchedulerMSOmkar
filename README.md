# Distributed AI Job Scheduler

A priority-based job scheduler for AI workloads with support for multi-node jobs, resource-aware scheduling, and priority-based eviction.

## Architecture

The system consists of two separate Flask microservices:

- **Scheduler** (port 5000): Accepts job submissions, manages the priority queue, makes scheduling decisions, handles cancellation, and triggers eviction of low-priority jobs.
- **Executor** (port 5001): Manages compute nodes, tracks GPU/memory allocation, spawns worker threads to simulate job execution, and calls back to the scheduler on completion.

### How a Job Flows Through the System

```
User submits job ──> Scheduler enqueues (priority queue)
                         │
                         ├── Node available? ──> Assign to node ──> Executor spawns worker thread
                         │                                              │
                         │                                              ├── sleep(run_time_in_seconds)
                         │                                              │
                         │                                              └── POST /complete callback ──> Scheduler marks COMPLETED
                         │
                         └── No node? ──> Check eviction candidates
                                              │
                                              ├── Lower-priority job found ──> Evict it ──> Assign new job
                                              │
                                              └── No candidate ──> Job stays QUEUED
```

## Prerequisites

- **Python 3.9+** (tested with 3.9, 3.10, 3.11, 3.12)
- **pip** (comes with Python)
- **make** (optional, for shortcut commands)

No database, Docker, or external services required — everything runs in-memory.

## Installation & Local Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd distributedScheduler

# 2. (Recommended) Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

This installs Flask, requests, pytest, and pytest-cov — nothing else.

## Running the Application

There are three ways to run the system, from simplest to most flexible:

### Option 1: Automated Demo (single command, recommended for first run)

```bash
python3 demo.py
```

This starts both services, registers a node, and walks through job execution, cancellation, and eviction automatically. See [Live Demo](#live-demo) below for details.

### Option 2: Using the CLI (two terminals)

```bash
# Terminal 1 — Start the Executor (with 2 pre-registered nodes, 8 GPUs each)
python3 cli.py start-executor --nodes 2 --gpus 8 --memory 65536

# Terminal 2 — Start the Scheduler
python3 cli.py start-scheduler

# Terminal 3 — Submit jobs, check status, etc.
python3 cli.py submit --name "train-resnet" --gpus 4 --priority high --runtime 30
python3 cli.py status
python3 cli.py nodes
```

### Option 3: Using Make targets

```bash
# Terminal 1
make run-executor

# Terminal 2
make run-scheduler
```

### Option 4: Directly via Python

```bash
# Terminal 1
python3 run_executor.py

# Terminal 2
python3 run_scheduler.py
```

After either option, the services are available at:
- Scheduler: `http://localhost:5000`
- Executor: `http://localhost:5001`

### Verifying the Services Are Running

```bash
curl http://localhost:5000/api/v1/health
# {"service":"scheduler","status":"healthy"}

curl http://localhost:5001/api/v1/health
# {"service":"executor","status":"healthy"}
```

## Running Tests

```bash
# All tests (205 unit + integration tests)
make test

# With coverage report
make test-cov

# Or directly with pytest
python3 -m pytest tests/ -v
```

## Live Demo

The `demo.py` script is a **self-contained, narrated walkthrough** that starts both services, registers a compute node, and demonstrates all three core use cases:

| Scenario | What It Shows |
|----------|---------------|
| Job Execution | A job is submitted, runs on a node for 5s, and auto-completes via worker callback |
| Job Cancellation | A long-running job is cancelled mid-execution; worker thread is interrupted, resources freed |
| Priority Eviction | A LOW-priority job occupies a node; a CRITICAL job arrives, triggers eviction, and takes over |

```bash
python3 demo.py
```

No manual setup needed — the script starts/stops the Executor and Scheduler automatically and prints clear, interview-friendly output with step-by-step explanations.

## CLI Reference

The `cli.py` utility provides a command-line interface for all operations. Every command supports `--help` for detailed flag descriptions.

```bash
python3 cli.py <command> [options]
```

### Available Commands

| Command | Description |
|---------|-------------|
| `start-executor` | Start the Executor service with pre-registered nodes |
| `start-scheduler` | Start the Scheduler service |
| `submit` | Submit a job for scheduling |
| `status` | List all jobs or get details for a specific job |
| `cancel` | Cancel a running or queued job |
| `nodes` | List all registered compute nodes |
| `register-node` | Register a new compute node at runtime |

### Starting the Services

```bash
# Terminal 1 — Start executor with 2 nodes (8 GPUs, 64 GB each)
python3 cli.py start-executor --nodes 2 --gpus 8 --memory 65536

# Terminal 2 — Start scheduler
python3 cli.py start-scheduler
```

You can customise ports and URLs:

```bash
python3 cli.py start-executor --port 6001 --scheduler-url http://localhost:6000
python3 cli.py start-scheduler --port 6000 --executor-url http://localhost:6001
```

### Submitting Jobs

```bash
# Simple job with defaults (1 GPU, 1024 MB, MEDIUM priority, 10s runtime)
python3 cli.py submit --name "train-resnet"

# GPU-intensive job with high priority
python3 cli.py submit --name "train-gpt" --gpus 4 --memory 32768 --priority high --runtime 60

# Multi-node distributed training job
python3 cli.py submit --name "train-llama" --gpus 8 --memory 65536 --priority critical --num-nodes 2 --runtime 120
```

Priority accepts friendly names (`low`, `medium`, `high`, `critical`) or numeric values (`0`-`3`).

### Checking Job Status

```bash
# List all jobs (tabular output)
python3 cli.py status

# Get details for a specific job
python3 cli.py status <job_id>

# Filter by status
python3 cli.py status --filter running
python3 cli.py status --filter completed
python3 cli.py status --filter evicted
```

### Cancelling Jobs

```bash
python3 cli.py cancel <job_id>
```

### Managing Nodes

```bash
# List all compute nodes with resource usage
python3 cli.py nodes

# Register an additional node at runtime
python3 cli.py register-node --gpus 4 --memory 32768
```

### End-to-End CLI Example

This walkthrough shows job execution, cancellation, and eviction using the CLI:

```bash
# --- Setup (two terminals) ---
# Terminal 1:
python3 cli.py start-executor --nodes 1 --gpus 8 --memory 65536
# Terminal 2:
python3 cli.py start-scheduler

# --- Terminal 3: Interact with the system ---

# 1. Submit a short job — it will auto-complete after 5 seconds
python3 cli.py submit --name "quick-job" --gpus 4 --priority medium --runtime 5
# Output:
#   Job submitted successfully!
#     ID:       a1b2c3d4-...
#     Status:   running

# 2. Check status — should show RUNNING, then COMPLETED after ~5s
python3 cli.py status
python3 cli.py nodes

# 3. Submit a long-running job, then cancel it
python3 cli.py submit --name "long-job" --gpus 4 --priority high --runtime 300
python3 cli.py cancel <job_id_from_step_3>
# Output:
#   Job a1b2c3d4-... → cancelled

# 4. Demonstrate eviction:
#    Fill the node with a LOW-priority job, then submit a CRITICAL job
python3 cli.py submit --name "low-prio-job" --gpus 8 --priority low --runtime 300
python3 cli.py status   # low-prio-job is RUNNING, node fully occupied

python3 cli.py submit --name "critical-job" --gpus 8 --priority critical --runtime 5
python3 cli.py status   # low-prio-job → EVICTED, critical-job → RUNNING
python3 cli.py nodes    # Node now allocated to critical-job
```

## API Endpoints

### Scheduler (port 5000)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/jobs` | Submit a new job |
| GET | `/api/v1/jobs` | List all jobs (optional `?status=` filter) |
| GET | `/api/v1/jobs/<id>` | Get job details |
| POST | `/api/v1/jobs/<id>/cancel` | Cancel a job |
| POST | `/api/v1/jobs/<id>/complete` | Callback when job finishes |
| GET | `/api/v1/health` | Health check |

### Executor (port 5001)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/nodes` | Register a new node |
| GET | `/api/v1/nodes` | List available nodes |
| GET | `/api/v1/nodes/<id>` | Get node details |
| POST | `/api/v1/nodes/<id>/allocate` | Allocate resources on a node |
| POST | `/api/v1/nodes/<id>/release` | Release resources on a node |
| GET | `/api/v1/health` | Health check |

### Submit a Job via curl

```bash
curl -X POST http://localhost:5000/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "name": "train-llama",
    "config": {
      "gpus_required": 4,
      "memory_mb": 32768,
      "priority": 3,
      "num_nodes": 2,
      "run_time_in_seconds": 30
    }
  }'
```

### Job Configuration Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `gpus_required` | int | 1 | GPUs needed per node |
| `memory_mb` | int | 1024 | Memory in MB per node |
| `priority` | int | 1 | 0=LOW, 1=MEDIUM, 2=HIGH, 3=CRITICAL |
| `num_nodes` | int | 1 | Number of nodes required |
| `run_time_in_seconds` | float | 10.0 | Simulated execution duration |

### Job Statuses

| Status | Meaning |
|--------|---------|
| `queued` | Waiting in the priority queue for a node |
| `running` | Assigned to node(s), worker thread executing |
| `completed` | Finished successfully (auto-reported by worker) |
| `cancelled` | Manually cancelled by user |
| `evicted` | Pre-empted by a higher-priority job |
| `failed` | Completed with an error |

## Project Structure

```
distributedScheduler/
├── common/                  # Shared models, DTOs, interfaces, exceptions
│   ├── models/              # Job, Node, Priority, Status enums
│   ├── dto/                 # Request/Response data transfer objects
│   ├── interfaces/          # Abstract base classes (Scheduler, Queue, NodeManager)
│   └── exceptions.py
├── scheduler/               # Scheduler microservice
│   ├── api/                 # Flask routes and error handlers
│   ├── services/            # JobService, SchedulingService, EvictionService
│   ├── repositories/        # In-memory job repo (with secondary indexes), priority queue
│   ├── clients/             # HTTP client to call executor
│   ├── config.py
│   └── app.py               # App factory
├── executor/                # Executor microservice
│   ├── api/                 # Flask routes
│   ├── services/            # NodeService, ExecutionService (worker threads)
│   ├── repositories/        # In-memory node repo (with availability index)
│   ├── config.py
│   └── app.py               # App factory
├── tests/
│   ├── unit/                # Unit tests for all modules
│   └── integration/         # End-to-end scheduler ↔ executor tests
├── cli.py                   # CLI utility
├── demo.py                  # Automated narrated demo
├── run_scheduler.py         # Standalone scheduler runner
├── run_executor.py          # Standalone executor runner
├── requirements.txt
└── Makefile
```

