from flask import Flask, jsonify

from common.exceptions import (
    InsufficientResourcesError,
    NodeNotFoundError,
    SchedulerError,
)


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(NodeNotFoundError)
    def handle_not_found(error: NodeNotFoundError):
        return jsonify({"error": str(error)}), 404

    @app.errorhandler(InsufficientResourcesError)
    def handle_insufficient(error: InsufficientResourcesError):
        return jsonify({"error": str(error)}), 409

    @app.errorhandler(SchedulerError)
    def handle_scheduler_error(error: SchedulerError):
        return jsonify({"error": str(error)}), 500

    @app.errorhandler(ValueError)
    def handle_value_error(error: ValueError):
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(400)
    def handle_bad_request(error):
        return jsonify({"error": "Bad request"}), 400

    @app.errorhandler(404)
    def handle_404(error):
        return jsonify({"error": "Not found"}), 404

    @app.errorhandler(500)
    def handle_500(error):
        return jsonify({"error": "Internal server error"}), 500
