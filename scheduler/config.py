from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulerConfig:
    executor_base_url: str = "http://localhost:5001"
    debug: bool = False
