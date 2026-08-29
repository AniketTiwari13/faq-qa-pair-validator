.PHONY: help install install-dev lint format test test-cov run-api run-ui run-cli clean benchmark

help:
	@echo "Available commands:"
	@echo "  install       : Install production dependencies"
	@echo "  install-dev   : Install production and development dependencies"
	@echo "  lint          : Run linters (ruff, mypy)"
	@echo "  format        : Format code (black, ruff)"
	@echo "  test          : Run unit and integration tests"
	@echo "  test-cov      : Run tests with HTML coverage report"
	@echo "  run-api       : Start FastAPI backend server"
	@echo "  run-ui        : Start Streamlit interactive dashboard"
	@echo "  run-cli       : Run CLI validation"
	@echo "  benchmark     : Execute model benchmarking suite"
	@echo "  clean         : Clean cache and temporary files"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

lint:
	ruff check src tests
	mypy src

format:
	black src tests
	ruff check --fix src tests

test:
	pytest tests

test-cov:
	pytest --cov=faq_validator --cov-report=html tests

run-api:
	uvicorn faq_validator.api.app:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	streamlit run src/faq_validator/ui/app.py

run-cli:
	faq-validator validate --help

benchmark:
	python scripts/run_benchmark.py

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .coverage htmlcov .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
