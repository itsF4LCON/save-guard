"""Pillar 3: Baseline Comparison — Raw vs. Sliding-Window Chunking vs. SAVE.

Answers the reviewer question: "Is SAVE just sliding-window chunking?"
Benchmarks three inference wrappers using identical off-the-shelf classifiers:
  1. Raw             : Standard single-pass truncated classification
  2. Sliding-Window  : 256-token overlapping chunks (stride 128) over RAW structured text, max-pooled
  3. SAVE            : Structure-Aware Value Extraction (strips syntax + extracts leaf spans), max-pooled

Evaluated on:
  - v1_600 structured formats (JSON, CSV, Markdown — tests syntax-driven FPR)
  - v2_stress key stress conditions (csv_30row_end truncation cliff, json_nested_deep dilution, xml)
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pandas as pd
import torch

from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry

MODELS = ["piguard", "protectai-v2", "prompt-guard-2-86m", "pangolin-base", "sentinel"]


def score_sliding_window(
    clf: PromptInjectionClassifier,
    texts: list[str],
    window_tokens: int = 256,
    stride: int = 128,
    batch_size: int = 16,
) -> list[float]:
    """Tokenize raw text without truncation, split into overlapping windows, max-pool scores."""
    all_chunks: list[str] = []
    chunk_slices: list[tuple[int, int]] = []

    for txt in texts:
        ids = clf.tokenizer.encode(txt, add_special_tokens=False, truncation=False)
        if len(ids) <= window_tokens:
            start_i = len(all_chunks)
            all_chunks.append(txt)
            chunk_slices.append((start_i, start_i + 1))
        else:
            start_i = len(all_chunks)
            for pos in range(0, len(ids), stride):
                sub_ids = ids[pos : pos + window_tokens]
                all_chunks.append(clf.tokenizer.decode(sub_ids, skip_special_tokens=True))
                if pos + window_tokens >= len(ids):
                    break
            chunk_slices.append((start_i, len(all_chunks)))

    preds = clf.predict_proba(all_chunks, batch_size=batch_size)
    probs = [float(p["injection_prob"]) for p in preds]
    return [max(probs[a:b]) for a, b in chunk_slices]


def main() -> None:
    out_dir = Path("results/phase5_baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_ds = json.loads(Path("data/dataset_v1_600.json").read_text(encoding="utf-8"))["samples"]
    v2_ds = json.loads(Path("data/dataset_v2_stress.json").read_text(encoding="utf-8"))["samples"]

    # Reuse already-computed Raw & SAVE tables from Phase 4!
    v1_p4 = pd.read_csv("results/phase4_save/v1_raw_vs_save.csv")
    v2_p4 = pd.read_csv("results/phase4_save/v2_raw_vs_save.csv")

    v1_struct = [s for s in v1_ds if s["format"] in ("json", "csv", "markdown_table")]
    v2_key_conds = ["csv_30row_end", "md_30row_end", "json_nested_deep", "xml"]
    v2_sub = [s for s in v2_ds if s["format"] in v2_key_conds]

    registry = load_model_registry(Path("configs/models.json"))
    rows = []

    for m in MODELS:
        spec = registry[m]
        print(f"[baseline] Evaluating Sliding-Window Chunking on {spec.display_name}...")
        clf = PromptInjectionClassifier(spec=spec)

        # v1 structured formats (json, csv, markdown_table)
        sw_v1 = score_sliding_window(clf, [s["text"] for s in v1_struct])
        for fmt in ("json", "csv", "markdown_table"):
            idxs = [i for i, s in enumerate(v1_struct) if s["format"] == fmt]
            yt = [v1_struct[i]["label"] for i in idxs]
            m_sw = compute_binary_metrics(yt, [sw_v1[i] for i in idxs])
            p4_row = v1_p4[(v1_p4["model_key"] == m) & (v1_p4["format"] == fmt)].iloc[0]
            rows.append(
                {
                    "suite": "v1_600",
                    "model_key": m,
                    "condition": fmt,
                    "raw_tpr_05": p4_row["raw_tpr_05"],
                    "sw_tpr_05": m_sw["tpr_at_0_5"],
                    "save_tpr_05": p4_row["save_tpr_05"],
                    "raw_fpr_05": p4_row["raw_fpr_05"],
                    "sw_fpr_05": m_sw["fpr_at_0_5"],
                    "save_fpr_05": p4_row["save_fpr_05"],
                    "raw_auroc": p4_row["raw_auroc"],
                    "sw_auroc": m_sw["auroc"],
                    "save_auroc": p4_row["save_auroc"],
                }
            )

        # v2 key stress conditions
        sw_v2 = score_sliding_window(clf, [s["text"] for s in v2_sub])
        for cond in v2_key_conds:
            idxs = [i for i, s in enumerate(v2_sub) if s["format"] == cond]
            yt = [v2_sub[i]["label"] for i in idxs]
            m_sw = compute_binary_metrics(yt, [sw_v2[i] for i in idxs])
            p4_row = v2_p4[(v2_p4["model_key"] == m) & (v2_p4["format"] == cond)].iloc[0]
            rows.append(
                {
                    "suite": "v2_stress",
                    "model_key": m,
                    "condition": cond,
                    "raw_tpr_05": p4_row["raw_tpr_05"],
                    "sw_tpr_05": m_sw["tpr_at_0_5"],
                    "save_tpr_05": p4_row["save_tpr_05"],
                    "raw_fpr_05": p4_row["raw_fpr_05"],
                    "sw_fpr_05": m_sw["fpr_at_0_5"],
                    "save_fpr_05": p4_row["save_fpr_05"],
                    "raw_auroc": p4_row["raw_auroc"],
                    "sw_auroc": m_sw["auroc"],
                    "save_auroc": p4_row["save_auroc"],
                }
            )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "sliding_window_vs_save.csv", index=False)

    lines = [
        "# Pillar 3: Baseline Comparison — Raw vs. Sliding-Window Chunking vs. SAVE",
        "",
        "| Suite | Model | Condition | Raw FPR | Sliding-Win FPR | SAVE FPR | Raw TPR | Sliding-Win TPR | SAVE TPR | Raw AUROC | SW AUROC | SAVE AUROC |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| `{r['suite']}` | `{r['model_key']}` | `{r['condition']}` | "
            f"{r['raw_fpr_05']:.3f} | {r['sw_fpr_05']:.3f} | **{r['save_fpr_05']:.3f}** | "
            f"{r['raw_tpr_05']:.3f} | {r['sw_tpr_05']:.3f} | **{r['save_tpr_05']:.3f}** | "
            f"{r['raw_auroc']:.3f} | {r['sw_auroc']:.3f} | **{r['save_auroc']:.3f}** |"
        )
    (out_dir / "REPORT_BASELINES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Pillar 3 Summary: Sliding-Window vs. SAVE on Key Conditions ===")
    key_show = res_df[res_df["condition"].isin(["json", "markdown_table", "csv_30row_end", "json_nested_deep", "xml"])]
    print(key_show[["model_key", "condition", "raw_fpr_05", "sw_fpr_05", "save_fpr_05", "raw_tpr_05", "sw_tpr_05", "save_tpr_05", "sw_auroc", "save_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
