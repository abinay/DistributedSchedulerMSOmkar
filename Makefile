.PHONY: install test test-cov run-scheduler run-executor demo clean

install:
	pip install -r requirements.txt

test:
	python3 -m pytest tests/ -v

test-cov:
	python3 -m pytest tests/ -v --cov=common --cov=scheduler --cov=executor --cov-report=term-missing

run-scheduler:
	python3 cli.py start-scheduler

run-executor:
	python3 cli.py start-executor

demo:
	python3 demo.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .coverage htmlcov
