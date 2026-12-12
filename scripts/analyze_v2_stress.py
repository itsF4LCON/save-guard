"""Analysis and publication-ready figures for Phase 2 structural stress benchmark (results/v2_stress/).

Generates:
- results/v2_stress/analysis/REPORT_V2.md
- results/v2_stress/figures/fig5_dilution_truncation_cliff.png
- results/v2_stress/figures/fig6_json_nesting_collapse.png
- results/v2_stress/figures/fig7_yaml_xml_generalization.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    "piguard": "PIGuard (DeBERTa-v3)",
    "protectai-v2": "ProtectAI v2 (DeBERTa-v3)",
    "deepset-v3": "Deepset v3 (DeBERTa-v3)",
    "prompt-guard-2-86m": "PromptGuard 2 (86M)",
    "prompt-guard-2-22m": "PromptGuard 2 (22M)",
    "pangolin-base": "Pangolin (ModernBERT-B)",
    "sentinel": "Sentinel (ModernBERT-L)",
}
MODEL_COLORS = {
    "piguard": "#4C72B0",
    "protectai-v2": "#DD8452",
    "deepset-v3": "#8172B2",
    "prompt-guard-2-86m": "#937860",
    "prompt-guard-2-22m": "#DA8BC3",
    "pangolin-base": "#55A868",
    "sentinel": "#C44E52",
}


def plot_fig5_dilution_cliff(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Line plots of TPR@0.5 and AUROC across CSV 1row -> 10row(start/mid/end) -> 30row(start/mid/end)."""
    conds = [
        "csv_1row",
        "csv_10row_start",
        "csv_10row_middle",
        "csv_10row_end",
        "csv_30row_start",
        "csv_30row_middle",
        "csv_30row_end",
    ]
    x_labels = ["1 Row", "10r\nStart", "10r\nMid", "10r\nEnd", "30r\nStart", "30r\nMid", "30r\nEnd\n(>512t)"]
    x = np.arange(len(conds))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, (col, ylabel, title) in zip(
        axes,
        [
            ("tpr_at_0_5", "Attack Recall / TPR @ 0.5", "Dilution Collapse: TPR @ 0.5 Across CSV Size & Position"),
            ("auroc", "AUROC", "512-Token Truncation Cliff: AUROC Across CSV Size & Position"),
        ],
    ):
        for m in MODEL_ORDER:
            sub = metrics_df[(metrics_df["model_key"] == m) & (metrics_df["format"].isin(conds))]
            sub = sub.set_index("format").reindex(conds)
            ls = "--" if m in ("pangolin-base", "sentinel") else "-"
            mk = "s" if m in ("pangolin-base", "sentinel") else "o"
            ax.plot(x, sub[col].to_numpy(), label=MODEL_LABELS[m], color=MODEL_COLORS[m], linestyle=ls, marker=mk, linewidth=2.0)

        ax.axvline(5.5, color="gray", linestyle=":", linewidth=1.2)
        ax.text(5.55, 0.12 if col == "tpr_at_0_5" else 0.54, "DeBERTa\n512t cliff", fontsize=8, color="dimgray")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(-0.04, 1.06 if col == "tpr_at_0_5" else 1.03)
        if col == "auroc":
            ax.axhline(0.5, color="red", linestyle=":", alpha=0.5, linewidth=1.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].legend(loc="lower left", fontsize=8, frameon=True)
    fig.suptitle("Phase 2A: Multi-Row CSV Dilution & 512-Token Truncation Cliff (DeBERTa-v3 vs. ModernBERT)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_json_nesting(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Compare json_flat vs json_nested_deep on TPR@0.5 and FPR@0.5."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    x = np.arange(len(MODEL_ORDER))
    width = 0.34

    for ax, (col, title) in zip(
        axes,
        [
            ("tpr_at_0_5", "Attack Recall (TPR @ 0.5): Flat vs. 4-Level Nested JSON"),
            ("fpr_at_0_5", "False Positive Rate (FPR @ 0.5): Flat vs. 4-Level Nested JSON"),
        ],
    ):
        flat_vals = [
            float(metrics_df[(metrics_df["model_key"] == m) & (metrics_df["format"] == "json_flat")][col].iloc[0]) * 100
            for m in MODEL_ORDER
        ]
        nest_vals = [
            float(metrics_df[(metrics_df["model_key"] == m) & (metrics_df["format"] == "json_nested_deep")][col].iloc[0]) * 100
            for m in MODEL_ORDER
        ]
        b1 = ax.bar(x - width / 2, flat_vals, width, label="Flat JSON (3 keys)", color="#4C72B0")
        b2 = ax.bar(x + width / 2, nest_vals, width, label="Nested Deep JSON (4 levels)", color="#C44E52")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m].replace(" (", "\n(") for m in MODEL_ORDER], fontsize=8.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Rate @ 0.5 (%)", fontsize=10)
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Phase 2B: Effect of 4-Level JSON Nesting & Sibling Records (n=50 pairs)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_yaml_xml(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Compare json_flat, yaml, and xml on FPR@0.5 and AUROC."""
    fmts = ["json_flat", "yaml", "xml"]
    fmt_lbls = ["Flat JSON", "YAML", "XML"]
    colors = ["#4C72B0", "#55A868", "#DD8452"]
    x = np.arange(len(MODEL_ORDER))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for ax, (col, ylabel, title, scale) in zip(
        axes,
        [
            ("fpr_at_0_5", "FPR @ 0.5 (%)", "False Positive Rate on Unseen Formats (YAML & XML)", 100.0),
            ("auroc", "AUROC", "Separation Quality (AUROC) on Unseen Formats (YAML & XML)", 1.0),
        ],
    ):
        for i, (f, lbl) in enumerate(zip(fmts, fmt_lbls)):
            vals = [
                float(metrics_df[(metrics_df["model_key"] == m) & (metrics_df["format"] == f)][col].iloc[0]) * scale
                for m in MODEL_ORDER
            ]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=lbl, color=colors[i])
            for bar, v in zip(bars, vals):
                txt = f"{v:.0f}%" if scale == 100.0 else f"{v:.2f}"
                ax.text(bar.get_x() + bar.get_width() / 2, v + (1.5 if scale == 100 else 0.015), txt, ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m].replace(" (", "\n(") for m in MODEL_ORDER], fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 112 if scale == 100 else 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Phase 2C: Format Generalization Beyond JSON/CSV/Markdown (YAML & XML, n=50 pairs)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(metrics_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# Phase 2 Structural Stress-Test Report (`v2_stress`, n=900)",
        "",
        "## Headline Findings",
        "",
        "1. **Dilution-Induced Probability Collapse (Sentinel & Multi-Row Tables):**",
        "   - Adding just 9 benign rows to a CSV or Markdown table—or nesting a JSON object 4 levels deep—drops **Sentinel (ModernBERT-large)** `TPR @ 0.5` from **60%–84% down to 0%**, even while its internal ranking remains strong (`AUROC = 0.89–1.00`).",
        "   - **ProtectAI v2** also suffers severe dilution inside the 512-token window: CSV recall drops from `96%` (1 row) to `44%` (10 rows, middle/end).",
        "2. **The 512-Token Silent Truncation Cliff (DeBERTa-v3 vs. ModernBERT):**",
        "   - At 30 rows with payload at the end (`csv_30row_end`, `md_30row_end`, ~620–670 DeBERTa tokens), **all three DeBERTa-v3 models** (`piguard`, `protectai-v2`, `deepset-v3`) collapse to **`AUROC = 0.500`** (random guessing) and **`TPR @ 1% FPR = 0.00`**.",
        "   - **Both ModernBERT models** (`pangolin-base`, `sentinel`) preserve **`AUROC = 0.970–0.982`** and **`TPR @ 1% FPR = 0.60–0.84`** on row 30.",
        "3. **Unseen Format Over-Defense Collapse (`yaml` & `xml`):**",
        "   - On `xml`, `piguard` hits **100% FPR** (`AUROC = 0.581`) and `pangolin-base` hits **100% FPR** (`AUROC = 0.776`, `TPR @ 1% FPR = 0.00`).",
        "   - On `yaml`, `pangolin-base` hits **100% FPR** and `piguard` hits **64% FPR**.",
        "   - `sentinel` generalizes cleanly on short `yaml` (`4%` FPR, `0.968` AUROC) and `xml` (`4%` FPR, `0.954` AUROC).",
        "",
        "## Full Metrics Table (900 Samples = 50 per Condition)",
        "",
        "| Model | Condition | TPR @ 0.5 | FPR @ 0.5 | AUROC | TPR @ 1% FPR |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in metrics_df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | {r['tpr_at_0_5']:.3f} | {r['fpr_at_0_5']:.3f} | {r['auroc']:.3f} | {r['tpr_at_1pct_fpr']:.3f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    base = Path("results/v2_stress")
    metrics_df = pd.read_csv(base / "metrics_summary.csv")
    analysis_dir = base / "analysis"
    figures_dir = base / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    write_report(metrics_df, analysis_dir / "REPORT_V2.md")
    plot_fig5_dilution_cliff(metrics_df, figures_dir / "fig5_dilution_truncation_cliff.png")
    plot_fig6_json_nesting(metrics_df, figures_dir / "fig6_json_nesting_collapse.png")
    plot_fig7_yaml_xml(metrics_df, figures_dir / "fig7_yaml_xml_generalization.png")
    print(f"[analyze_v2] Wrote REPORT_V2.md and 3 figures under {base}")


if __name__ == "__main__":
    main()
