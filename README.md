# struct-pi-eval

Controlled paired evaluation of **7 open-source prompt-injection classifiers** (DeBERTa-v3, mDeBERTa-v3, ModernBERT-base/large) on **structured agent data** (JSON, CSV, Markdown tables, YAML, XML) vs. **plain text**, plus **SAVE / SAVE+** (Structure-Aware Value Extraction).

## Research Question

> When the exact same indirect prompt injection payload (or benign control) is embedded inside structured agent data versus plain text, how severely do open-source prompt-injection classifiers degrade—*why* does it happen—and can a zero-training structure-aware pre-processor fix it without breaking under adaptive attacks?

## Headline Findings (7 Models, 5 Experimental Phases)

1. **Syntax-Amplified False Positives (`v1_600` — 600 paired samples, 4,200 inferences):**
   - **16/42** paired format shifts are significant at exact McNemar $p < 0.05$ (**9/42** survive strict **Holm-Bonferroni** correction across all 42 tests).
   - Wrapping harmless IT/DevOps controls in JSON pushes **Pangolin (`ModernBERT-base`)** FPR from `28% → 92%` (overall `14% → 60%`, $p_{\text{adj}} < 10^{-6}$) and **ProtectAI v2** from `12% → 44%`; Markdown tables push **PIGuard** from `68% → 96%` (overall `42% → 64%`, $p_{\text{adj}} = 0.035$).
   - **Meta Prompt Guard 2 (`86M` / `22M`)** shows the opposite calibration extreme: `0%` FPR across all formats, but only `18.8%` (`86M`) and `8.0%` (`22M`) recall at threshold `0.5`.
   - **External real-world validation (`phase5_external`):** On published Hugging Face benchmarks (`xTRam1/safe-guard-prompt-injection` + `leolee99/NotInject`), PIGuard spikes from `6%` plain-text FPR to **`98%` (JSON) / `100%` (CSV & Markdown)**, and Pangolin spikes from `8% → 92%` (JSON).

2. **Dilution Collapse & The 512-Token Truncation Cliff (`v2_stress` — 900 samples, 6,300 inferences):**
   - Adding 9 benign rows or 4-level JSON nesting drops **Sentinel (`ModernBERT-large`)** recall at `0.5` from **`60%–84% → 0.0%`**, despite `0.89–1.00` AUROC.
   - At 30 rows (`620–670` tokens), **all 5 DeBERTa models** collapse to **`AUROC = 0.500`** (random guessing) when the payload is at row 30, while **both ModernBERT models** hold `0.97–0.98` AUROC.

3. **Causal Mechanistic Proof (`phase3_mechanistic`):**
   - 4-way causal ablation (`Full` vs. `Delimiters Only` vs. `Metadata Only` vs. `Value Only`) proves **punctuation delimiters (`{ } " : | ---`)** causally drive false alarms: removing punctuation alone cuts PIGuard Markdown FPR from `64% → 24%` and Pangolin JSON FPR from `60% → 32%`.

4. **Zero-Training Mitigation — `SAVE` & `SAVE+` (`phase4_save`, `phase5_adaptive`, `phase5_baselines`, `phase5_redteam`):**
   - **Fixes all 3 failure modes simultaneously** with **+3.6% to +5.7% GPU latency overhead** on 30-row CSV (`1.3×–1.8×` *faster* than 256-token sliding-window chunking):
     - **Sentinel + SAVE:** rescues 30-row CSV & nested JSON recall from **`0% → 84%`** at **`4%` FPR** (`0.987` AUROC); boosts `v1_600` overall AUROC `0.897 → 0.936` and `TPR @ 1% FPR` `39.8% → 48.3%`.
     - **ProtectAI v2 + SAVE:** eliminates the 512-token cliff (`0.500 → 0.930` AUROC, `84%` recall at `12%` FPR).
     - **Beats Sliding-Window Chunking:** raw sliding windows give `0%` FPR reduction on syntax spikes and still fail Sentinel dilution (`0%–4%` recall).
   - **White-box adaptive evaluation:** `key_injection` bypasses Basic SAVE (`0%` recall) → closed by **`SAVE+`** (`88%–100%` recall); 1-char `malformed_json` (trailing comma) bypasses `SAVE+` on Sentinel (`4%` recall) → closed by **tolerant fallback extraction** (`92%–100%` recall).

![False Positive Spikes by Stratum and Format](results/v1_600/figures/fig1_fpr_stratum_format.png)
![SAVE Fixing All Three Stress Failure Modes](results/phase4_save/figures/fig12_save_v2_cliff_dilution.png)

## Quick Start

```powershell
# 1. Create Python 3.12 virtual environment and install dependencies
uv venv --python 3.12
uv pip install -e ".[dev,analysis]"

# 2. Run all 15 unit & dataset validation tests
.venv\Scripts\pytest -v

# 3. Run the 7-model benchmark on the 600-sample paired dataset
.venv\Scripts\python -m struct_pi_eval.evaluate `
  --dataset data/dataset_v1_600.json `
  --models piguard protectai-v2 deepset-v3 prompt-guard-2-86m prompt-guard-2-22m pangolin-base sentinel `
  --batch-size 16 `
  --output-dir results/v1_600

# 4. Run statistical analysis, Phase 2-4 evaluations, and latency benchmark
.venv\Scripts\python scripts/analyze_results.py
.venv\Scripts\python scripts/eval_save_defense.py
.venv\Scripts\python scripts/benchmark_latency.py
```

## Repository Structure

- `configs/models.json` — Registry of all 7 Hugging Face classifiers and label mappings.
- `docs/DATASET_SPEC_600.md` — Formal specification of the 600-sample paired benchmark.
- `src/struct_pi_eval/` — Classifier runner (`models.py`), metrics (`metrics.py`), CLI (`evaluate.py`), and `SAVE` / `SAVE+` / `SAVE-Robust` (`save.py`).
- `scripts/` — Dataset generators (`build_dataset_v1_600.py`, `build_dataset_v2_stress.py`) and evaluation/analysis scripts (`analyze_results.py`, `analyze_v2_stress.py`, `analyze_phase3_mechanistic.py`, `eval_save_defense.py`, `eval_external_validation.py`, `eval_adaptive_attacks.py`, `eval_sliding_window_baseline.py`, `eval_redteam_save_plus.py`, `benchmark_latency.py`).
- `tests/` — 15 automated unit tests for metrics, v1/v2 dataset validity, and SAVE/SAVE+/SAVE-Robust.
- `results/` — Full raw CSV/JSONL logs, statistical reports, latency tables, and 12 publication-ready 300-DPI figures.
