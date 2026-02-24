from __future__ import annotations

from flask import Blueprint, request, jsonify

from common.dto.node_dto import NodeResponse
from common.exceptions import NodeNotFoundError
from executor.services.node_service import NodeService


def create_executor_blueprint(node_service: NodeService) -> Blueprint:
    bp = Blueprint("executor", __name__, url_prefix="/api/v1")

    @bp.route("/nodes", methods=["POST"])
    def register_node():
        data = request.get_json(silent=True) or {}
        total_gpus = data.get("total_gpus", 8)
        total_memory_mb = data.get("total_memory_mb", 65536)

        if total_gpus < 1 or total_memory_mb < 1:
            return jsonify({"error": "Resources must be positive"}), 400

        node = node_service.register_node(total_gpus, total_memory_mb)
        return jsonify(NodeResponse.from_node(node).to_dict()), 201

    @bp.route("/nodes", methods=["GET"])
    def list_nodes():
        nodes = node_service.get_available_nodes()
        return jsonify([NodeResponse.from_node(n).to_dict() for n in nodes])

    @bp.route("/nodes/<node_id>", methods=["GET"])
    def get_node(node_id: str):
        node = node_service.get_node(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)
        return jsonify(NodeResponse.from_node(node).to_dict())

    @bp.route("/nodes/<node_id>/allocate", methods=["POST"])
    def allocate_node(node_id: str):
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Request body required"}), 400

        required = {"job_id", "gpus", "memory_mb"}
        missing = required - set(data.keys())
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400

        node_service.allocate(
            node_id,
            gpus=data["gpus"],
            memory_mb=data["memory_mb"],
            job_id=data["job_id"],
            run_time_in_seconds=data.get("run_time_in_seconds", 10.0),
        )
        return jsonify({"status": "allocated"})

    @bp.route("/nodes/<node_id>/release", methods=["POST"])
    def release_node(node_id: str):
        data = request.get_json(silent=True)
        if not data or "job_id" not in data:
            return jsonify({"error": "job_id is required"}), 400

        ok = node_service.release(node_id, data["job_id"])
        if not ok:
            return jsonify({"error": "Job ID mismatch or not allocated"}), 409
        return jsonify({"status": "released"})

    @bp.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "healthy", "service": "executor"})

    return bp
