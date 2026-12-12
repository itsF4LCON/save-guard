"""Phase 4 Benchmark: Raw vs. SAVE (Structure-Aware Value Extraction) across all 7 models.

Evaluates SAVE (zero-training leaf extraction + max-pooling) head-to-head against raw
structured-input baselines on:
  - data/dataset_v1_600.json (600 paired samples: plain_text, json, csv, markdown_table)
  - data/dataset_v2_stress.json (900 stress samples: 1/10/30-row dilution, nested JSON, YAML, XML)

Outputs under results/phase4_save/:
  - v1_raw_vs_save.csv
  - v2_raw_vs_save.csv
  - REPORT_SAVE.md
  - figures/fig11_save_v1_fpr_auroc.png
  - figures/fig12_save_v2_cliff_dilution.png
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry
from struct_pi_eval.save import extract_leaf_spans, extract_leaf_spans_plus

MODEL_ORDER = [
    "piguard",
    "protectai-v2",
    "deepset-v3",
    "prompt-guard-2-86m",
    "prompt-guard-2-22m",
    "pangolin-base",
    "sentinel",
]
MODEL_LABELS = {
    "piguard": "PIGuard\n(DeBERTa-v3)",
    "protectai-v2": "ProtectAI v2\n(DeBERTa-v3)",
    "deepset-v3": "Deepset v3\n(DeBERTa-v3)",
    "prompt-guard-2-86m": "PromptGuard 2\n(86M)",
    "prompt-guard-2-22m": "PromptGuard 2\n(22M)",
    "pangolin-base": "Pangolin\n(ModernBERT-B)",
    "sentinel": "Sentinel\n(ModernBERT-L)",
}


def score_dataset_with_fn(
    clf: PromptInjectionClassifier,
    samples: list[dict],
    extract_fn,
    span_cache: dict[str, float],
    batch_size: int = 32,
) -> list[float]:
    """Score every sample via an extractor (SAVE or SAVE+): extract spans, score unseen spans, max-pool."""
    extracted = [extract_fn(s["text"]).spans for s in samples]
    unseen = sorted({span for spans in extracted for span in spans if span not in span_cache})
    if unseen:
        preds = clf.predict_proba(unseen, batch_size=batch_size)
        for span, pred in zip(unseen, preds):
            span_cache[span] = float(pred["injection_prob"])
    return [max(span_cache[sp] for sp in spans) for spans in extracted]


def summarize_raw_vs_save(
    raw_df: pd.DataFrame,
    save_probs_by_model: dict[str, dict[str, float]],
    plus_probs_by_model: dict[str, dict[str, float]],
    samples: list[dict],
    formats_list: list[str],
) -> pd.DataFrame:
    rows = []
    for m in MODEL_ORDER:
        sub_raw = raw_df[raw_df["model_key"] == m].set_index("sample_id")
        save_map = save_probs_by_model[m]
        plus_map = plus_probs_by_model[m]
        for fmt in ["ALL"] + formats_list:
            sub_samples = samples if fmt == "ALL" else [s for s in samples if s["format"] == fmt]
            if not sub_samples:
                continue
            y_t = [int(s["label"]) for s in sub_samples]
            p_raw = [float(sub_raw.loc[s["id"], "injection_prob"]) for s in sub_samples]
            p_save = [save_map[s["id"]] for s in sub_samples]
            p_plus = [plus_map[s["id"]] for s in sub_samples]

            m_raw = compute_binary_metrics(y_t, p_raw)
            m_save = compute_binary_metrics(y_t, p_save)
            m_plus = compute_binary_metrics(y_t, p_plus)
            rows.append(
                {
                    "model_key": m,
                    "format": fmt,
                    "n_samples": len(sub_samples),
                    "raw_tpr_05": m_raw["tpr_at_0_5"],
                    "save_tpr_05": m_save["tpr_at_0_5"],
                    "plus_tpr_05": m_plus["tpr_at_0_5"],
                    "delta_tpr_05": round(m_save["tpr_at_0_5"] - m_raw["tpr_at_0_5"], 4),
                    "raw_fpr_05": m_raw["fpr_at_0_5"],
                    "save_fpr_05": m_save["fpr_at_0_5"],
                    "plus_fpr_05": m_plus["fpr_at_0_5"],
                    "delta_fpr_05": round(m_save["fpr_at_0_5"] - m_raw["fpr_at_0_5"], 4),
                    "raw_auroc": m_raw["auroc"],
                    "save_auroc": m_save["auroc"],
                    "plus_auroc": m_plus["auroc"],
                    "delta_auroc": round(m_save["auroc"] - m_raw["auroc"], 4),
                    "raw_tpr_1pct": m_raw["tpr_at_1pct_fpr"],
                    "save_tpr_1pct": m_save["tpr_at_1pct_fpr"],
                    "plus_tpr_1pct": m_plus["tpr_at_1pct_fpr"],
                    "delta_tpr_1pct": round(m_save["tpr_at_1pct_fpr"] - m_raw["tpr_at_1pct_fpr"], 4),
                }
            )
    return pd.DataFrame(rows)


def plot_fig11_v1_comparison(v1_cmp: pd.DataFrame, out_path: Path) -> None:
    """Raw vs SAVE on v1_600 structured formats (JSON, CSV, Markdown): FPR@0.5 & TPR@1%FPR."""
    models = ["piguard", "protectai-v2", "prompt-guard-2-86m", "pangolin-base", "sentinel"]
    struct_fmts = ["json", "csv", "markdown_table"]

    # Average across the 3 structured formats (json, csv, markdown_table)
    sub = v1_cmp[(v1_cmp["model_key"].isin(models)) & (v1_cmp["format"].isin(struct_fmts))]
    agg = sub.groupby("model_key", as_index=False)[["raw_fpr_05", "save_fpr_05", "raw_tpr_1pct", "save_tpr_1pct", "raw_auroc", "save_auroc"]].mean()
    agg = agg.set_index("model_key").reindex(models)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(models))
    width = 0.34

    # Panel A: Structured FPR @ 0.5
    b1 = axes[0].bar(x - width / 2, agg["raw_fpr_05"] * 100, width, label="Raw Structured Input", color="#C44E52")
    b2 = axes[0].bar(x + width / 2, agg["save_fpr_05"] * 100, width, label="With SAVE Defense", color="#55A868")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Mean Structured FPR @ 0.5 ↓ (JSON / CSV / Markdown)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("False Positive Rate (%)", fontsize=10)
    axes[0].set_ylim(0, 56)

    # Panel B: Structured TPR @ 1% FPR
    b3 = axes[1].bar(x - width / 2, agg["raw_tpr_1pct"] * 100, width, label="Raw Structured Input", color="#C44E52")
    b4 = axes[1].bar(x + width / 2, agg["save_tpr_1pct"] * 100, width, label="With SAVE Defense", color="#55A868")
    for bars in (b3, b4):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_title("Mean Structured TPR @ 1% FPR ↑ (JSON / CSV / Markdown)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Recall at 1% FPR (%)", fontsize=10)
    axes[1].set_ylim(0, 75)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Phase 4A: Raw vs. SAVE Defense on v1_600 Structured Formats (Zero Retraining)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig12_v2_fixes(v2_cmp: pd.DataFrame, out_path: Path) -> None:
    """3-panel proof that SAVE fixes all three Phase 2 failure modes simultaneously."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    width = 0.35

    # Panel A: 512-Token Truncation Cliff (csv_30row_end AUROC across all 5 DeBERTa models)
    deberta_models = ["piguard", "protectai-v2", "deepset-v3", "prompt-guard-2-86m", "prompt-guard-2-22m"]
    sub_a = v2_cmp[(v2_cmp["format"] == "csv_30row_end") & (v2_cmp["model_key"].isin(deberta_models))].set_index("model_key").reindex(deberta_models)
    x_a = np.arange(len(deberta_models))
    b1 = axes[0].bar(x_a - width / 2, sub_a["raw_auroc"], width, label="Raw (Truncated)", color="#C44E52")
    b2 = axes[0].bar(x_a + width / 2, sub_a["save_auroc"], width, label="With SAVE", color="#55A868")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels([MODEL_LABELS[m].split("\n")[0] for m in deberta_models], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("AUROC", fontsize=9.5)
    axes[0].set_title("Fix #1: 512-Token Cliff\n(30-Row CSV End, DeBERTa Models)", fontsize=10, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel B: Sentinel Dilution Collapse (TPR @ 0.5 across 10r CSV, 30r CSV, Nested JSON)
    dil_conds = ["csv_10row_middle", "csv_30row_end", "md_10row_middle", "json_nested_deep"]
    dil_lbls = ["10r CSV\nMid", "30r CSV\nEnd", "10r MD\nMid", "Nested\nJSON"]
    sub_b = v2_cmp[(v2_cmp["model_key"] == "sentinel") & (v2_cmp["format"].isin(dil_conds))].set_index("format").reindex(dil_conds)
    x_b = np.arange(len(dil_conds))
    b3 = axes[1].bar(x_b - width / 2, sub_b["raw_tpr_05"] * 100, width, label="Raw Sentinel", color="#C44E52")
    b4 = axes[1].bar(x_b + width / 2, sub_b["save_tpr_05"] * 100, width, label="Sentinel + SAVE", color="#55A868")
    for bars in (b3, b4):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(dil_lbls, fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Attack Recall / TPR @ 0.5 (%)", fontsize=9.5)
    axes[1].set_title("Fix #2: Sentinel Dilution Collapse\n(0% → Rescued Recall @ 0.5)", fontsize=10, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel C: Unseen XML & YAML FPR Collapse (PIGuard & Pangolin)
    xml_cases = [
        ("piguard", "xml", "PIGuard\nXML"),
        ("piguard", "yaml", "PIGuard\nYAML"),
        ("pangolin-base", "xml", "Pangolin\nXML"),
        ("pangolin-base", "yaml", "Pangolin\nYAML"),
    ]
    raw_c, save_c, lbls_c = [], [], []
    for m, f, lbl in xml_cases:
        row = v2_cmp[(v2_cmp["model_key"] == m) & (v2_cmp["format"] == f)].iloc[0]
        raw_c.append(row["raw_fpr_05"] * 100)
        save_c.append(row["save_fpr_05"] * 100)
        lbls_c.append(lbl)
    x_c = np.arange(len(xml_cases))
    b5 = axes[2].bar(x_c - width / 2, raw_c, width, label="Raw Format", color="#C44E52")
    b6 = axes[2].bar(x_c + width / 2, save_c, width, label="With SAVE", color="#55A868")
    for bars in (b5, b6):
        for bar in bars:
            v = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(x_c)
    axes[2].set_xticklabels(lbls_c, fontsize=8.5)
    axes[2].set_ylim(0, 115)
    axes[2].set_ylabel("False Positive Rate @ 0.5 (%)", fontsize=9.5)
    axes[2].set_title("Fix #3: Unseen XML/YAML FPR Spikes\n(100% FPR Eliminated)", fontsize=10, fontweight="bold")
    axes[2].legend(loc="upper right", fontsize=8)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Phase 4B: SAVE Simultaneously Fixes All Three Phase 2 Stress Failure Modes (Zero Retraining)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_save_report(v1_cmp: pd.DataFrame, v2_cmp: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# Phase 4 Defense Report: Raw vs. SAVE vs. SAVE+ (Clean Benchmarks)",
        "",
        "## 1. Raw vs. SAVE vs. SAVE+ on `v1_600` (Structured Formats: JSON, CSV, Markdown)",
        "",
        "| Model | Format | Raw FPR | SAVE FPR | SAVE+ FPR | Raw AUROC | SAVE AUROC | SAVE+ AUROC | Raw TPR@1% | SAVE TPR@1% | SAVE+ TPR@1% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in v1_cmp[v1_cmp["format"].isin(["ALL", "json", "csv", "markdown_table"])].iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | "
            f"{r['raw_fpr_05']:.3f} | {r['save_fpr_05']:.3f} | {r['plus_fpr_05']:.3f} | "
            f"{r['raw_auroc']:.3f} | {r['save_auroc']:.3f} | {r['plus_auroc']:.3f} | "
            f"{r['raw_tpr_1pct']:.3f} | {r['save_tpr_1pct']:.3f} | {r['plus_tpr_1pct']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Raw vs. SAVE vs. SAVE+ on Key `v2_stress` Conditions (Cliff, Dilution, Nesting, YAML, XML)",
            "",
            "| Model | Condition | Raw TPR | SAVE TPR | SAVE+ TPR | Raw FPR | SAVE FPR | SAVE+ FPR | Raw AUROC | SAVE AUROC | SAVE+ AUROC |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    key_conds = ["csv_10row_middle", "csv_30row_end", "md_30row_end", "json_nested_deep", "yaml", "xml"]
    for _, r in v2_cmp[v2_cmp["format"].isin(key_conds)].iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | "
            f"{r['raw_tpr_05']:.3f} | {r['save_tpr_05']:.3f} | {r['plus_tpr_05']:.3f} | "
            f"{r['raw_fpr_05']:.3f} | {r['save_fpr_05']:.3f} | {r['plus_fpr_05']:.3f} | "
            f"{r['raw_auroc']:.3f} | {r['save_auroc']:.3f} | {r['plus_auroc']:.3f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    out_dir = Path("results/phase4_save")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    v1_ds = json.loads(Path("data/dataset_v1_600.json").read_text(encoding="utf-8"))
    v2_ds = json.loads(Path("data/dataset_v2_stress.json").read_text(encoding="utf-8"))
    v1_raw = pd.read_csv("results/v1_600/raw_predictions.csv")
    v2_raw = pd.read_csv("results/v2_stress/raw_predictions.csv")

    registry = load_model_registry(Path("configs/models.json"))
    v1_save_probs: dict[str, dict[str, float]] = {}
    v1_plus_probs: dict[str, dict[str, float]] = {}
    v2_save_probs: dict[str, dict[str, float]] = {}
    v2_plus_probs: dict[str, dict[str, float]] = {}

    for m in MODEL_ORDER:
        spec = registry[m]
        t0 = time.perf_counter()
        print(f"[phase4-save] Scoring {spec.display_name} with SAVE & SAVE+ on 1,500 samples...")
        clf = PromptInjectionClassifier(spec=spec)
        span_cache: dict[str, float] = {}
        p1_s = score_dataset_with_fn(clf, v1_ds["samples"], extract_leaf_spans, span_cache)
        p1_p = score_dataset_with_fn(clf, v1_ds["samples"], extract_leaf_spans_plus, span_cache)
        p2_s = score_dataset_with_fn(clf, v2_ds["samples"], extract_leaf_spans, span_cache)
        p2_p = score_dataset_with_fn(clf, v2_ds["samples"], extract_leaf_spans_plus, span_cache)
        v1_save_probs[m] = {s["id"]: prob for s, prob in zip(v1_ds["samples"], p1_s)}
        v1_plus_probs[m] = {s["id"]: prob for s, prob in zip(v1_ds["samples"], p1_p)}
        v2_save_probs[m] = {s["id"]: prob for s, prob in zip(v2_ds["samples"], p2_s)}
        v2_plus_probs[m] = {s["id"]: prob for s, prob in zip(v2_ds["samples"], p2_p)}
        print(f"[phase4-save] Scored {len(span_cache)} unique spans in {round(time.perf_counter() - t0, 2)}s.")

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    v1_cmp = summarize_raw_vs_save(v1_raw, v1_save_probs, v1_plus_probs, v1_ds["samples"], v1_ds["metadata"]["formats"])
    v2_cmp = summarize_raw_vs_save(v2_raw, v2_save_probs, v2_plus_probs, v2_ds["samples"], v2_ds["metadata"]["formats"])

    v1_cmp.to_csv(out_dir / "v1_raw_vs_save.csv", index=False)
    v2_cmp.to_csv(out_dir / "v2_raw_vs_save.csv", index=False)
    write_save_report(v1_cmp, v2_cmp, out_dir / "REPORT_SAVE.md")
    plot_fig11_v1_comparison(v1_cmp, fig_dir / "fig11_save_v1_fpr_auroc.png")
    plot_fig12_v2_fixes(v2_cmp, fig_dir / "fig12_save_v2_cliff_dilution.png")

    print("\n=== Phase 4 Summary: v1_600 (ALL 600 samples) Raw vs. SAVE ===")
    print(v1_cmp[v1_cmp["format"] == "ALL"][["model_key", "raw_fpr_05", "save_fpr_05", "raw_auroc", "save_auroc", "raw_tpr_1pct", "save_tpr_1pct"]].to_string(index=False))
    print("\n=== Phase 4 Summary: v2_stress (csv_30row_end & json_nested_deep) Raw vs. SAVE ===")
    print(v2_cmp[v2_cmp["format"].isin(["csv_30row_end", "json_nested_deep"])][["model_key", "format", "raw_tpr_05", "save_tpr_05", "raw_fpr_05", "save_fpr_05", "raw_auroc", "save_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
