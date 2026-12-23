.PHONY: install api dashboard test lint demo docker

install:
	python -m pip install -e ".[dev]"

api:
	codetrace serve --port 8000

dashboard:
	streamlit run src/codetrace/dashboard/app.py --server.port 8501

test:
	pytest

lint:
	ruff check src tests

demo:
	codetrace demo

docker:
	docker compose up --build

