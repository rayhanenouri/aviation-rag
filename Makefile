.PHONY: setup install ingest run eval format lint clean help eval-freeze eval-perturb eval-judge eval-analyze

help:
	@echo "Aviation RAG - Makefile Commands"
	@echo "================================="
	@echo "setup     - Initial setup (venv + deps)"
	@echo "install   - Install dependencies only"
	@echo "ingest    - Run data ingestion pipeline"
	@echo "run       - Launch Streamlit interface"
	@echo "eval      - Run evaluation (with judge)"
	@echo "eval-fast - Run evaluation (no judge)"
	@echo "format    - Format code (black + isort)"
	@echo "lint      - Check code formatting"
	@echo "clean     - Remove cache and temp files"

setup:
	./setup.sh

install:
	pip install --upgrade pip
	pip install -r requirements.txt

ingest:
	python ingest.py

run:
	streamlit run app.py

eval:
	python -m src.evaluate

eval-fast:
	python -m src.evaluate --no-judge

format:
	black src/ app.py ingest.py
	isort src/ app.py ingest.py

lint:
	black --check src/ app.py ingest.py
	isort --check-only src/ app.py ingest.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".deepeval" -exec rm -rf {} + 2>/dev/null || true

# hallucination experiments (see experiments/hallucination/README.md)
eval-freeze:
	.venv/bin/python -m experiments.hallucination.freeze_outputs

eval-perturb:
	.venv/bin/python -m experiments.hallucination.perturb --n 20 --seed 13

eval-judge:
	.venv-eval/bin/python -m experiments.hallucination.score --dataset perturbed
	.venv-eval/bin/python -m experiments.hallucination.score --dataset hybrid_rerank
	.venv-eval/bin/python -m experiments.hallucination.score --dataset dense

eval-analyze:
	.venv-eval/bin/python -m experiments.hallucination.analyze
