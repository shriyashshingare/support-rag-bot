.PHONY: install test lint run docker
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check src tests
run:
	uvicorn ragbot.api:app --reload
docker:
	docker build -t 01-support-rag-bot . && docker run -p 8000:8000 --env-file .env 01-support-rag-bot
