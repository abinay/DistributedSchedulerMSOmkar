from flask import Flask, jsonify

from common.exceptions import (
    InvalidJobConfigError,
    JobAlreadyTerminalError,
    JobNotFoundError,
    SchedulerError,
)


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(JobNotFoundError)
    def handle_not_found(error: JobNotFoundError):
        return jsonify({"error": str(error)}), 404

    @app.errorhandler(JobAlreadyTerminalError)
    def handle_terminal(error: JobAlreadyTerminalError):
        return jsonify({"error": str(error)}), 409

    @app.errorhandler(InvalidJobConfigError)
    def handle_invalid_config(error: InvalidJobConfigError):
        return jsonify({"error": str(error)}), 400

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
