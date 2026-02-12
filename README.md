# dlt-abnormal-log-analyzer

AI abnormal log analyzer prototype for automotive DLT-like logs.

## What is implemented
- Software architecture (`docs/architecture.md`)
- DLT-like parser (`src/dlt_analyzer/parser.py`)
- Feature extraction (`src/dlt_analyzer/features.py`)
- Unsupervised anomaly model (`src/dlt_analyzer/model.py`)
- CLI for train/detect (`src/dlt_analyzer/cli.py`)
- Tests (`tests/`)

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
pytest -q
```

## Train

```bash
python -m dlt_analyzer.cli train --input data/normal.log --model-out artifacts/model.joblib
```

## Detect

```bash
python -m dlt_analyzer.cli detect --input data/candidate.log --model artifacts/model.joblib
```

Output is JSON with labels (`normal`/`abnormal`) and anomaly scores.

## Notes
- This version parses common **DLT-like text logs**.
- For proprietary/binary `.dlt` streams, add a dedicated decoder in ingestion.
