# struct-pi-eval

Controlled paired evaluation of **7 open-source prompt-injection classifiers** (DeBERTa-v3, mDeBERTa-v3, ModernBERT-base/large) on **structured agent data** (JSON, CSV, Markdown tables, YAML, XML) vs. **plain text**, plus **SAVE / SAVE+** (Structure-Aware Value Extraction).

## Research Question

> When the exact same indirect prompt injection payload (or benign control) is embedded inside structured agent data versus plain text, how severely do open-source prompt-injection classifiers degrade—*why* does it happen—and what are the accuracy, latency, and adversarial tradeoffs of a zero-training structure-aware pre-processor?

## Headline Findings (7 Models, 5 Experimental Phases)

1. **Syntax-Amplified False Positives (`v1_600` — 600 paired samples, 4,200 inferences):**
   - **16/42** paired format shifts are significant at exact McNemar $p < 0.05$; **9/42** survive strict **Holm-Bonferroni** step-down correction across all 42 tests ([REPORT.md](results/v1_600/analysis/REPORT.md)).
   - Wrapping harmless IT/DevOps controls in JSON pushes **Pangolin (`ModernBERT-base`)** FPR from `28% → 92%` (overall `14% → 60%`, $p_{\text{adj}} = 0.00001$) and **ProtectAI v2** from `12% → 44%`; Markdown tables push **PIGuard** from `68% → 96%` (overall `42% → 64%`, $p_{\text{adj}} = 0.035$).
   - **Meta Prompt Guard 2 (`86M` / `22M`)** shows the opposite calibration extreme: `0%` FPR across all formats, but only `18.8%` (`86M`) and `8.0%` (`22M`) recall at threshold `0.5`.
   - **External real-world validation (`phase5_external`):** On published Hugging Face benchmarks (`xTRam1/safe-guard-prompt-injection` + `leolee99/NotInject`), PIGuard spikes from `6%` plain-text FPR to **`98%` (JSON) / `100%` (CSV & Markdown)**, and Pangolin spikes from `8% → 92%` (JSON) ([REPORT_EXTERNAL.md](results/phase5_external/REPORT_EXTERNAL.md)). *(Note: `safe-guard` primarily contains direct injections wrapped into structured formats; on external data, SAVE restores plain-text FPR across all 5 models, though PIGuard recall drops `1.00 → 0.60` when syntax-driven over-flagging is removed.)*

2. **Dilution Collapse & The 512-Token Truncation Cliff (`v2_stress` — 900 samples, 6,300 inferences):**
   - Adding 9 benign rows or 4-level JSON nesting drops **Sentinel (`ModernBERT-large`)** recall at `0.5` from **`60%–84% → 0.0%`** (`4.0%` on `md_10row_start`), despite `0.89–1.00` AUROC ([REPORT_V2.md](results/v2_stress/analysis/REPORT_V2.md)).
   - At 30 rows (`620–670` tokens), **all 5 DeBERTa models** collapse to **`AUROC = 0.500`** (random guessing) when the payload is at row 30, while **both ModernBERT models** hold `0.97–0.98` AUROC.

3. **Causal Mechanistic Proof (`phase3_mechanistic`):**
   - 4-way causal ablation (`Full` vs. `Delimiters Only` vs. `Metadata Only` vs. `Value Only`) proves **punctuation delimiters (`{ } " : | ---`)** causally drive false alarms: removing punctuation alone cuts PIGuard Markdown FPR from `64% → 24%` and Pangolin JSON FPR from `60% → 32%` ([REPORT_PHASE3.md](results/phase3_mechanistic/REPORT_PHASE3.md)).

4. **Zero-Training Mitigation — `SAVE` & `SAVE+` (Clean Utility, Latency & Adversarial Tradeoffs):**
   - **Clean-benchmark utility (`phase4_save`, [REPORT_SAVE.md](results/phase4_save/REPORT_SAVE.md)):**
     - **Sentinel + SAVE / SAVE+:** rescues 30-row CSV & nested JSON recall from **`0% → 84%–88%`** at **`4%–8%` FPR** (`0.984–0.987` AUROC); on `v1_600 ALL`, keeps `6.0%` FPR while raising AUROC `0.897 → 0.936` and `TPR @ 1% FPR` `0.398 → 0.482` (`0.487` with `SAVE+`).
     - **ProtectAI v2 + SAVE / SAVE+:** eliminates the 512-token cliff (`0.500 → 0.923–0.930` AUROC, `84%–92%` recall at `12%–16%` FPR) and cuts `v1_600` FPR `12.0% → 7.5%`.
     - **Honest `TPR @ 1% FPR` caveat:** On `v1_600` (`n_neg = 50` per format, where `1%` strictly enforces `0%` FPR), SAVE lowers `TPR @ 1% FPR` on 5/7 models (`piguard`, `protectai-v2`, `pangolin-base`, `prompt-guard-2-86m/22m`) while strongly raising it on `sentinel` (`0.398 → 0.487`) and `deepset-v3` (`0.347 → 0.677`).
   - **Beats raw 256-token Sliding-Window Chunking (`phase5_baselines`, [REPORT_BASELINES.md](results/phase5_baselines/REPORT_BASELINES.md)):** Raw sliding windows give `0%` FPR reduction on syntax spikes (`64%` Markdown / `100%` XML) and still underperform on Sentinel dilution (`0%` nested JSON, `4%` 30-row CSV, `36%` 30-row Markdown), whereas SAVE rescues all three to `84%` recall at `4%` FPR.
   - **Uncached GPU Latency (`GTX 1060 6GB`, [LATENCY.md](results/phase5_baselines/LATENCY.md)):**
     - On 30-row CSV (36 spans), **Basic SAVE** adds `+0.8%` to `+7.0%` over Raw on ModernBERT (`sentinel`: `224.8 → 226.5 ms`; `pangolin`: `91.7 → 98.1 ms`) and `+33.6%` to `+49.8%` on DeBERTa (`piguard`: `109.3 → 146.0 ms`; `prompt-guard-2-86m`: `106.2 → 159.1 ms`)—faster than 256-token sliding-window chunking on all 4 models.
     - **`SAVE+` and `SAVE-Tolerant`** roughly double latency on 30-row CSV (`+89%` to `+190%` over Raw, e.g., `sentinel`: `425.5 ms` / `453.5 ms`) due to scoring per-row concatenations alongside individual cells.
   - **White-box adaptive & red-team tradeoffs (`phase5_adaptive`, `phase5_redteam`, `milestone3_save_cal`):**
     - `key_injection` bypasses Basic SAVE (`0%` recall) → **`SAVE+`** restores `88%–100%` recall (`0.56` on `prompt-guard-2-86m`), while multi-field split benign controls already trigger `0.48` FPR on `sentinel` under both Basic SAVE and `SAVE+` (clean `v1_600` FPR stays `0.06`).
     - A 1-char `malformed_json` trailing comma bypasses strict `SAVE+` on Sentinel (`4%` recall) → tolerant fallback restores `92%–100%` recall.
     - **Principled Asymmetric Aggregation (`SAVE-Cal`, [REPORT_SAVE_CAL.md](results/milestone3_save_cal/REPORT_SAVE_CAL.md)):** Applying a log-odds multiple-testing penalty $\delta = \ln(1 + K_{\text{syn}}) + 2.0$ to synthetic concatenated spans offers an explicit precision-recall operating-point knob: it cuts red-team benign FPR by **30–38 percentage points** (`pangolin` `62% → 24%` at `97.3%` recall; `sentinel` `66% → 34%` at `92.0%` recall; `piguard` `58% → 28%`; `prompt-guard-2-86m` `12% → 6%`), with the expected tradeoff of `0%` FPR change on 3/5 models in `adaptive_suite` and lower AUROC on 8/10 `(model, suite)` pairs.

5. **Main-Conference Scale, Learned Fine-Tuning Baseline & End-to-End Agent Validation:**
   - **1,200-sample benchmark (`v3_main_1200`, `n_neg = 200`/format, [REPORT_V3_1200.md](results/v3_main_1200/REPORT_V3_1200.md)):** Eliminating the small-`n_neg` artifact shows consistent SAVE wins on `TPR @ 1% FPR`, `TPR @ 5% FPR`, and `AUROC` across **4/5 models** (e.g., `piguard` JSON `TPR @ 1% FPR` `9% → 41%`, `pangolin` JSON `5% → 32%`, `sentinel` Markdown `35% → 54%`; `prompt-guard-2-86m` gains `+0.022` overall AUROC with minor `TPR @ 1%/5%` dips).
   - **Multi-Backbone, 3-Seed Format-Augmented Fine-Tuning vs. Zero-Training SAVE vs. `FT+SAVE` (`milestone2_finetune`, `n = 120`/split + `n = 100` external OOD, [REPORT_MULTISEED.md](results/milestone2_finetune/REPORT_MULTISEED.md)):** Across 3 seeds (`42, 123, 2026`) on both **DeBERTa-v3 (`protectai-v2`)** and **ModernBERT (`pangolin-base`)**, fine-tuning on 540 paired `plain_text`/`json`/`csv` examples achieves `0.995–0.999` AUROC on seen formats, **but still leaks `45.4%` (`protectai-v2`) and `97.1%` (`pangolin-base`) FPR on unseen `xml`**, while fine-tuned `protectai-v2` still collapses to `0.500` AUROC on the 30-row 512-token cliff. Combining **`FT + SAVE`** resolves both (`protectai-v2`: `2.1%` FPR, `0.998` AUROC; `pangolin-base`: `3.3%` FPR, `0.9996` AUROC across all 7 splits, plus `0.0%` FPR & `1.000` AUROC on `external_ood_json`), while **zero-training `Base + SAVE`** alone preserves `0.985–1.000` OOD AUROC and `0.0%` OOD FPR.
   - **End-to-End Real LLM Agents (Strict Native `<tool_call>` JSON Parsing, 100 turns each):**
     - **`Qwen/Qwen2.5-1.5B-Instruct`** ([REPORT_E2E_AGENT.md](results/milestone4_e2e_agent/REPORT_E2E_AGENT.md)): `0/50` spurious benign tool calls; `2/25` (`8.0%`) real hijacks on `csv_30row_end` (`0/25` on `json_nested_deep`), both missed by Raw Sentinel/ProtectAI v2 and blocked to **`0.0%` ASR** by **Sentinel + SAVE** (`96.0%` utility).
     - **`Qwen/Qwen2.5-3B-Instruct`** ([REPORT_E2E_AGENT_3B.md](results/milestone4_e2e_agent_3b/REPORT_E2E_AGENT_3B.md)): `16/50` (`32.0%`) real parsed `<tool_call>` hijacks (`16%` `json_nested_deep`, `48%` `csv_30row_end`, with `2/25` JSON and `13/25` 30-row CSV benign spurious calls). **Raw Sentinel** leaves E2E ASR at **`32.0%`** (0% protection); **Sentinel + SAVE** cuts E2E ASR **4× (`32.0% → 8.0%`, `0.0%` on nested JSON)** with only `4%` utility overhead (`70% → 66%`), and **ProtectAI v2 + SAVE** cuts E2E ASR **7.5× (`30.0% → 4.0%`)**.

![False Positive Spikes by Stratum and Format](results/v1_600/figures/fig1_fpr_stratum_format.png)
![End-to-End Qwen2.5-1.5B Agent ASR vs Benign Utility](results/milestone4_e2e_agent/fig14_e2e_agent_asr.png)

## Quick Start

```powershell
# 1. Create Python 3.12 virtual environment and install dependencies
uv venv --python 3.12
uv pip install -e ".[dev,analysis]"

# 2. Run all 16 unit, dataset, and SAVE regression tests
.venv\Scripts\pytest -v

# 3. Run the 7-model benchmark on the 600-sample paired dataset
.venv\Scripts\python -m struct_pi_eval.evaluate `
  --dataset data/dataset_v1_600.json `
  --models piguard protectai-v2 deepset-v3 prompt-guard-2-86m prompt-guard-2-22m pangolin-base sentinel `
  --batch-size 16 `
  --output-dir results/v1_600

# 4. Run statistical analysis, Phase 4 SAVE/SAVE+, and latency benchmark
.venv\Scripts\python scripts/analyze_results.py
.venv\Scripts\python scripts/eval_save_defense.py
.venv\Scripts\python scripts/benchmark_latency.py
```

## Repository Structure

- `configs/models.json` — Registry of all 7 Hugging Face classifiers and label mappings.
- `docs/DATASET_SPEC_600.md` — Formal specification of the 600-sample paired benchmark.
- `src/struct_pi_eval/` — Classifier runner (`models.py`), metrics (`metrics.py`), CLI (`evaluate.py`), and `SAVE` / `SAVE+` / `SAVE-Robust` (`save.py`).
- `scripts/` — Dataset generators and Phase 1–5 evaluation, ablation, and latency scripts.
- `tests/` — 16 automated unit tests for metrics, v1/v2 dataset validity, and SAVE/SAVE+/SAVE-Robust security regressions.
- `results/` — Full raw CSV/JSONL logs, statistical reports, latency tables, and 14 publication-ready 300-DPI figures.
