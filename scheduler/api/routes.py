from __future__ import annotations

from flask import Blueprint, request, jsonify

from common.dto.job_dto import JobResponse, JobSubmitRequest
from common.exceptions import InvalidJobConfigError, JobNotFoundError
from common.models.job import JobStatus, Priority
from scheduler.services.job_service import JobService


def create_scheduler_blueprint(job_service: JobService) -> Blueprint:
    bp = Blueprint("scheduler", __name__, url_prefix="/api/v1")

    @bp.route("/jobs", methods=["POST"])
    def submit_job():
        data = request.get_json(silent=True)
        if not data or "name" not in data:
            raise InvalidJobConfigError("Request body must include 'name'")

        try:
            submit_req = JobSubmitRequest.from_dict(data)
            config = submit_req.to_config()
        except (ValueError, KeyError) as exc:
            raise InvalidJobConfigError(str(exc)) from exc

        job = job_service.submit_job(submit_req.name, config)
        return jsonify(JobResponse.from_job(job).to_dict()), 201

    @bp.route("/jobs", methods=["GET"])
    def list_jobs():
        status_filter = request.args.get("status")
        if status_filter:
            try:
                status = JobStatus(status_filter)
            except ValueError:
                valid = [s.value for s in JobStatus]
                return jsonify({"error": f"Invalid status. Valid: {valid}"}), 400
            jobs = job_service.get_jobs_by_status(status)
        else:
            jobs = job_service.get_all_jobs()
        return jsonify([JobResponse.from_job(j).to_dict() for j in jobs])

    @bp.route("/jobs/<job_id>", methods=["GET"])
    def get_job(job_id: str):
        job = job_service.get_job(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return jsonify(JobResponse.from_job(job).to_dict())

    @bp.route("/jobs/<job_id>/cancel", methods=["POST"])
    def cancel_job(job_id: str):
        job = job_service.cancel_job(job_id)
        return jsonify(JobResponse.from_job(job).to_dict())

    @bp.route("/jobs/<job_id>/complete", methods=["POST"])
    def complete_job(job_id: str):
        """Callback endpoint for the executor to report job completion."""
        data = request.get_json(silent=True) or {}
        job_service.mark_completed(job_id, error=data.get("error"))
        return jsonify({"status": "ok"})

    @bp.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "healthy", "service": "scheduler"})

    return bp
