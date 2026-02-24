"""Run the Executor service on port 5001."""
import logging
from executor.app import create_executor_app
from executor.config import ExecutorConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

app = create_executor_app(ExecutorConfig(
    scheduler_callback_url="http://localhost:5000",
))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
