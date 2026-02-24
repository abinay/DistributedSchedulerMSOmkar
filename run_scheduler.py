"""Run the Scheduler service on port 5000."""
import logging
from scheduler.app import create_scheduler_app
from scheduler.config import SchedulerConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

app = create_scheduler_app(SchedulerConfig(
    executor_base_url="http://localhost:5001",
))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
