class SchedulerError(Exception):
    """Base exception for the scheduler system."""


class JobNotFoundError(SchedulerError):
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"Job not found: {job_id}")


class JobAlreadyTerminalError(SchedulerError):
    def __init__(self, job_id: str, status: str) -> None:
        self.job_id = job_id
        self.status = status
        super().__init__(f"Job {job_id} is already in terminal state: {status}")


class NodeNotFoundError(SchedulerError):
    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        super().__init__(f"Node not found: {node_id}")


class InsufficientResourcesError(SchedulerError):
    def __init__(self, message: str = "Insufficient resources") -> None:
        super().__init__(message)


class InvalidJobConfigError(SchedulerError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Invalid job configuration: {message}")
