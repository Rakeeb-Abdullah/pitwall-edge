PYTHON ?= .venv/bin/python
BROKER ?= localhost
PORT ?= 8080
LLM_BACKEND ?= ollama
LLM_MODEL ?= qwen2.5:3b

.PHONY: data train calibrate eval bench dashboard demo-local test lint

data:
	$(PYTHON) data/add_brake_temp.py
	$(PYTHON) data/create_splits.py

train:
	$(PYTHON) training/train.py

calibrate:
	$(PYTHON) training/calibrate.py

eval:
	$(PYTHON) training/evaluate.py --data data/faults/test.parquet

bench:
	$(PYTHON) edge/benchmark.py

dashboard:
	$(PYTHON) laptop/dashboard.py --broker $(BROKER) --port $(PORT)

demo-local:
	BROKER=$(BROKER) PORT=$(PORT) LLM_BACKEND=$(LLM_BACKEND) LLM_MODEL=$(LLM_MODEL) bash scripts/demo_local.sh

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
