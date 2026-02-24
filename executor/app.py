from __future__ import annotations

from flask import Flask

from executor.api.error_handlers import register_error_handlers
from executor.api.routes import create_executor_blueprint
from executor.config import ExecutorConfig
from executor.repositories.node_repository import InMemoryNodeRepository
from executor.services.execution_service import ExecutionService
from executor.services.node_service import NodeService


def create_executor_app(config: ExecutorConfig | None = None) -> Flask:
    """Application factory for the Executor Flask app."""
    if config is None:
        config = ExecutorConfig()

    app = Flask(__name__)
    app.config["DEBUG"] = config.debug

    node_repo = InMemoryNodeRepository()
    execution_service = ExecutionService(config.scheduler_callback_url)
    node_service = NodeService(node_repo, execution_service)

    bp = create_executor_blueprint(node_service)
    app.register_blueprint(bp)
    register_error_handlers(app)

    app.extensions["node_service"] = node_service
    app.extensions["node_repository"] = node_repo
    app.extensions["execution_service"] = execution_service

    return app
