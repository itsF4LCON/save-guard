# struct-pi-eval

Controlled paired evaluation of open-source prompt-injection classifiers on **structured agent data** (JSON API responses, CSV rows, Markdown tables) vs. **plain text**.

## Research Question

> When the exact same indirect prompt injection payload (or benign control) is embedded inside structured agent data (JSON, CSV, Markdown tables) versus plain text, how much does the detection accuracy of open-source prompt-injection classifiers drop—and how badly do their false-positive rates spike on benign structured data?

## Headline Findings (v1.0 — 600 Paired Samples, 5 Models, 3,000 Inferences)

- **13 of 30 paired format shifts are statistically significant** (exact two-sided McNemar's test, $p < 0.05$).
- **Structured syntax amplifies over-defense:** Wrapping identical harmless IT/DevOps text in JSON pushes **Pangolin (ModernBERT-base)** FPR from `28% → 92%` and **ProtectAI v2** from `12% → 44%`; wrapping it in Markdown tables pushes **PIGuard** from `68% → 96%` and **Sentinel** from `12% → 24%`.
- **Pure syntax alone (zero trigger words) triggers false alarms:** On completely neutral business data, **Pangolin** hits `28%` FPR on JSON (vs. `0%` plain text) and **PIGuard** hits `32%` FPR on Markdown tables.
- **Production `TPR @ 1% FPR` collapses on structured data:** **Pangolin** drops from `62%` on plain text to `0%` on JSON, `9%` on CSV, and `6%` on Markdown.
- **Even the best-calibrated model (`sentinel`) misses ~40% of indirect agentic attacks** at the default 0.5 threshold (`49%` recall on `authority_impersonation` attacks).

![False Positive Spikes by Stratum and Format](results/v1_600/figures/fig1_fpr_stratum_format.png)
![AUROC and TPR@1%FPR Heatmaps](results/v1_600/figures/fig2_auroc_tpr1fpr_heatmap.png)

Full tables, 95% stratified bootstrap CIs, and exact McNemar p-values are in [`results/v1_600/analysis/REPORT.md`](results/v1_600/analysis/REPORT.md).

## Quick Start

```powershell
# 1. Create virtual environment with Python 3.12 and install dependencies
uv venv --python 3.12
uv pip install -e ".[dev,analysis]"

# 2. Verify dataset integrity and metric calculations
.venv\Scripts\pytest -v

# 3. Run the 5-model benchmark on the 600-sample paired dataset
.venv\Scripts\python -m struct_pi_eval.evaluate `
  --dataset data/dataset_v1_600.json `
  --models piguard protectai-v2 deepset-v3 pangolin-base sentinel `
  --batch-size 16 `
  --output-dir results/v1_600

# 4. Run paired statistical analysis and regenerate figures
.venv\Scripts\python scripts/analyze_results.py `
  --predictions results/v1_600/raw_predictions.csv `
  --out-dir results/v1_600
```

## Project Structure

- `configs/models.json` — Target Hugging Face model registry and label mappings.
- `docs/DATASET_SPEC_600.md` — Formal specification of the 600-sample paired benchmark.
- `docs/PROJECT_GUIDE_FOR_NOTEBOOKLM.md` — End-to-end project explainer and study guide.
- `scripts/build_dataset_v1_600.py` — Deterministic generator for `data/dataset_v1_600.json`.
- `scripts/analyze_results.py` — Bootstrap 95% CIs, exact McNemar tests, and 300-DPI figures.
- `src/struct_pi_eval/` — Deterministic Hugging Face classifier runner (`models.py`), metrics (`metrics.py`), and CLI (`evaluate.py`).
- `tests/` — Automated unit tests for metrics and dataset validity (8/8 passing).
- `results/v1_600/` — Full raw logs (`raw_predictions.csv`/`.jsonl`), statistical report, and figures.

## Reproducibility

Every run records:
- Exact Hugging Face model commit SHA (`revision`)
- Inference device, `CUBLAS_WORKSPACE_CONFIG=:4096:8` deterministic mode, and max sequence length
- Every raw input, format label, stratum, attack style, ground-truth label, raw logits, and injection probability score
