.PHONY: install install-dev install-all run-web check lint test

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt -r requirements-dev.txt

install-all:
	pip install -r requirements.txt -r requirements-dev.txt -r requirements-optional.txt

run-web:
	python main.py --web --host 127.0.0.1 --port 8000

lint:
	ruff check .

check: lint
	python -m compileall main.py

test:
	pytest
