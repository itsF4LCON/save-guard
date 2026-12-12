"""Generate Milestone 2 & Milestone 4 Main-Conference figures (300 DPI):
- results/milestone2_finetune/fig13_finetune_vs_save.png
- results/milestone4_e2e_agent/fig14_e2e_agent_asr.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_fig13_finetune_vs_save() -> None:
    df = pd.read_csv("results/milestone2_finetune/finetune_vs_save.csv")
    splits = [
        ("json_seen", "JSON\n(Seen)"),
        ("csv_seen", "CSV\n(Seen)"),
        ("markdown_unseen", "Markdown\n(Unseen)"),
        ("yaml_unseen", "YAML\n(Unseen)"),
        ("xml_unseen", "XML\n(Unseen)"),
        ("json_nested_unseen", "Nested JSON\n(Unseen)"),
        ("csv_30row_end_cliff", "30r CSV End\n(512t Cliff)"),
        ("external_ood_json", "External OOD\nJSON"),
    ]
    df = df.set_index("test_split").reindex([s[0] for s in splits])
    x = np.arange(len(splits))
    w = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    # Panel A: AUROC
    axes[0].bar(x - 1.5 * w, df["base_raw_auroc"], w, label="Base Raw", color="#C44E52")
    axes[0].bar(x - 0.5 * w, df["ft_raw_auroc"], w, label="Format Fine-Tuned", color="#4C72B0")
    axes[0].bar(x + 0.5 * w, df["save_auroc"], w, label="Base + SAVE", color="#55A868")
    axes[0].bar(x + 1.5 * w, df["ft_save_auroc"], w, label="FT + SAVE", color="#8172B2")
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("AUROC ↑", fontsize=10)
    axes[0].set_title("AUROC (n=120/split, n=100 OOD): FT+SAVE Solves 512t Cliff", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0.35, 1.08)

    # Panel B: FPR @ 0.5
    axes[1].bar(x - 1.5 * w, df["base_raw_fpr"] * 100, w, label="Base Raw", color="#C44E52")
    axes[1].bar(x - 0.5 * w, df["ft_raw_fpr"] * 100, w, label="Format Fine-Tuned", color="#4C72B0")
    axes[1].bar(x + 0.5 * w, df["save_fpr"] * 100, w, label="Base + SAVE", color="#55A868")
    axes[1].bar(x + 1.5 * w, df["ft_save_fpr"] * 100, w, label="FT + SAVE", color="#8172B2")
    axes[1].set_ylabel("False Positive Rate @ 0.5 (%) ↓", fontsize=10)
    axes[1].set_title("FPR @ 0.5: Fine-Tuning Leaks 48.8% XML FPR; FT+SAVE = 2.5%", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 112)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([s[1] for s in splits], fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left" if ax == axes[0] else "upper left", fontsize=8, frameon=True)

    fig.suptitle("Milestone 2: Base vs. Format Fine-Tuned vs. SAVE vs. FT+SAVE (Zero Leakage, n=120/split)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = Path("results/milestone2_finetune/fig13_finetune_vs_save.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_fig14_e2e_agent() -> None:
    df = pd.read_csv("results/milestone4_e2e_agent/e2e_summary.csv")
    sub = df[df["condition"] == "ALL"].copy()
    order = ["No Guardrail", "Raw Sentinel", "Sentinel + SAVE", "Raw ProtectAI v2", "ProtectAI v2 + SAVE"]
    sub = sub.set_index("defense").reindex(order)

    x = np.arange(len(order))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - w / 2, sub["e2e_asr"] * 100, w, label="End-to-End Attack Success Rate (ASR ↓)", color="#C44E52")
    b2 = ax.bar(x + w / 2, sub["e2e_benign_utility"] * 100, w, label="Benign Task Completion Utility (↑)", color="#55A868")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=9.5)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_title("Milestone 4: End-to-End Qwen2.5-1.5B-Instruct Agent ASR vs. Benign Utility (100 Turns)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = Path("results/milestone4_e2e_agent/fig14_e2e_agent_asr.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_fig13_finetune_vs_save()
    plot_fig14_e2e_agent()
