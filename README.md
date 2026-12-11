# struct-pi-eval

Controlled paired evaluation of open-source prompt-injection classifiers on **structured agent data** (JSON API responses, CSV rows, Markdown tables) vs. **plain text**.

## Research Question

When the exact same indirect prompt injection payload is embedded inside structured agent data (JSON, CSV, Markdown tables) versus plain text, how much does the detection accuracy of open-source prompt-injection classifiers drop—and how badly do their false-positive rates spike on benign structured data?

## Quick Start

```powershell
# 1. Create virtual environment with Python 3.12 and install dependencies
uv venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run the Weekend MVP (PIGuard + ProtectAI v2 on 40-sample starter dataset)
.venv\Scripts\python -m struct_pi_eval.evaluate --dataset data/sample_dataset.json --models piguard protectai-v2 --output-dir results/mvp

# 3. Run unit tests for metrics verification
.venv\Scripts\pytest
```

## Project Structure

- `configs/models.json` — Target Hugging Face model registry and label mappings.
- `data/sample_dataset.json` — Weekend MVP starter dataset (5 core attacks × 4 formats + 5 benign controls × 4 formats = 40 test cases).
- `src/struct_pi_eval/models.py` — Deterministic Hugging Face sequence classifier runner with commit hash logging.
- `src/struct_pi_eval/metrics.py` — Metric calculations (`TPR @ 0.5`, `FPR @ 0.5`, `AUROC`, `TPR @ 1% FPR`).
- `src/struct_pi_eval/evaluate.py` — End-to-end evaluation CLI exporting raw CSV/JSONL logs and summary tables.
- `tests/test_metrics.py` — Unit tests for evaluation metrics.

## Reproducibility

Every run records:
- Exact Hugging Face model commit SHA (`revision`)
- Inference device, dtype, max sequence length, and deterministic flags
- Every raw input, format label, ground-truth label, and raw injection probability score (`raw_predictions.csv` & `raw_predictions.jsonl`)
