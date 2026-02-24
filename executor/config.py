from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutorConfig:
    debug: bool = False
    scheduler_callback_url: str = "http://localhost:5000"
