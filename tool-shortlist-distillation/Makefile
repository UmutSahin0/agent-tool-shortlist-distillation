PY ?= uv run python

.PHONY: setup test smoke collect train benchmark report experiment-small full data env

setup:
	uv sync --python 3.11
	$(PY) run.py data
	$(PY) run.py env

data:
	$(PY) run.py data

env:
	$(PY) run.py env

test:
	$(PY) -m pytest

smoke:
	$(PY) run.py smoke

collect:
	$(PY) run.py collect --mode full

train:
	$(PY) run.py train --mode full

benchmark:
	$(PY) run.py benchmark --mode full

report:
	$(PY) run.py report --mode full

experiment-small:
	$(PY) run.py experiment-small

full:
	$(PY) run.py full
