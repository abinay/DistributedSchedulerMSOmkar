from __future__ import annotations

from flask import Flask

from scheduler.api.error_handlers import register_error_handlers
from scheduler.api.routes import create_scheduler_blueprint
from scheduler.clients.executor_client import ExecutorClient
from scheduler.config import SchedulerConfig
from scheduler.repositories.job_repository import InMemoryJobRepository
from scheduler.repositories.queue_repository import InMemoryPriorityQueue
from scheduler.services.eviction_service import EvictionService
from scheduler.services.job_service import JobService
from scheduler.services.scheduling_service import PriorityFirstFitScheduler


def create_scheduler_app(config: SchedulerConfig | None = None) -> Flask:
    """Application factory for the Scheduler Flask app."""
    if config is None:
        config = SchedulerConfig()

    app = Flask(__name__)
    app.config["DEBUG"] = config.debug

    job_repo = InMemoryJobRepository()
    job_queue = InMemoryPriorityQueue()
    scheduler = PriorityFirstFitScheduler()
    executor_client = ExecutorClient(config.executor_base_url)
    eviction_service = EvictionService(scheduler, job_repo, executor_client)
    job_service = JobService(
        job_repo, job_queue, scheduler, eviction_service, executor_client
    )

    bp = create_scheduler_blueprint(job_service)
    app.register_blueprint(bp)
    register_error_handlers(app)

    app.extensions["job_service"] = job_service
    app.extensions["job_repository"] = job_repo
    app.extensions["job_queue"] = job_queue

    return app
