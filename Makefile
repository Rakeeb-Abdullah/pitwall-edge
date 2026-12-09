.PHONY: data test lint

data:
	python data/add_brake_temp.py
	python data/create_splits.py

test:
	pytest -v

lint:
	ruff check .
	ruff format --check .
