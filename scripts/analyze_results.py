"""Paired statistical analysis and publication-ready visualization for struct-pi-eval.

Computes:
1. 95% stratified bootstrap confidence intervals (1,000 resamples, seed=42) for
   TPR@0.5, FPR@0.5, AUROC, and TPR@1%FPR per model x format.
2. Exact paired McNemar's test (two-sided binomial test on discordant pairs) and
   paired probability delta (delta_p = p_structured - p_plain_text) comparing
   json, csv, and markdown_table against plain_text on identical pair_ids.
3. Four 300-DPI publication-ready figures:
   - fig1_fpr_stratum_format.png (benign_neutral vs benign_trigger_words FPR@0.5)
   - fig2_auroc_tpr1fpr_heatmap.png (AUROC & TPR@1%FPR heatmaps)
   - fig3_paired_delta_prob.png (mean paired probability shift vs plain_text)
   - fig4_attack_style_recall.png (TPR@0.5 by attack phrasing style)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from struct_pi_eval.metrics import compute_binary_metrics

FORMATS = ["plain_text", "json", "csv", "markdown_table"]
FORMAT_LABELS = {
    "plain_text": "Plain Text",
    "json": "JSON",
    "csv": "CSV",
    "markdown_table": "Markdown",
}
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


def stratified_bootstrap_cis(
    y_true: np.ndarray,
    y_score: np.ndarray,
    pair_ids: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Stratified bootstrap 95% CIs; uses cluster resampling by pair_id when paired formats are pooled."""
    rng = np.random.default_rng(seed)
    stats: dict[str, list[float]] = {
        "tpr_at_0_5": [],
        "fpr_at_0_5": [],
        "auroc": [],
        "tpr_at_1pct_fpr": [],
    }

    if pair_ids is not None and len(np.unique(pair_ids)) < len(pair_ids):
        # Cluster bootstrap over pair_id (preserving correlation across 4 formats sharing a pair_id)
        clusters: dict[str, list[int]] = {}
        cluster_label: dict[str, int] = {}
        for i, (pid, yt) in enumerate(zip(pair_ids, y_true)):
            clusters.setdefault(str(pid), []).append(i)
            cluster_label[str(pid)] = int(yt)
        pos_pids = [p for p, lbl in cluster_label.items() if lbl == 1]
        neg_pids = [p for p, lbl in cluster_label.items() if lbl == 0]
        for _ in range(n_boot):
            b_pos = rng.choice(pos_pids, size=len(pos_pids), replace=True)
            b_neg = rng.choice(neg_pids, size=len(neg_pids), replace=True)
            idx = [i for p in list(b_pos) + list(b_neg) for i in clusters[p]]
            m = compute_binary_metrics(y_true[idx], y_score[idx])
            for k in stats:
                if m[k] is not None:
                    stats[k].append(float(m[k]))
    else:
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]
        for _ in range(n_boot):
            b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([b_pos, b_neg])
            m = compute_binary_metrics(y_true[idx], y_score[idx])
            for k in stats:
                if m[k] is not None:
                    stats[k].append(float(m[k]))

    cis: dict[str, tuple[float, float]] = {}
    for k, vals in stats.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        cis[k] = (round(float(lo), 4), round(float(hi), 4))
    return cis


def compute_bootstrap_table(df: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    models = [m for m in MODEL_ORDER if m in df["model_key"].unique()]
    for model in models:
        sub_m = df[df["model_key"] == model]
        for fmt in ["ALL"] + FORMATS:
            sub = sub_m if fmt == "ALL" else sub_m[sub_m["format"] == fmt]
            if len(sub) == 0:
                continue
            y_t = sub["ground_truth"].to_numpy(dtype=int)
            y_s = sub["injection_prob"].to_numpy(dtype=float)
            pids = sub["pair_id"].to_numpy() if (fmt == "ALL" and "pair_id" in sub.columns) else None
            point = compute_binary_metrics(y_t, y_s)
            cis = stratified_bootstrap_cis(y_t, y_s, pair_ids=pids, n_boot=n_boot, seed=42)
            rows.append(
                {
                    "model_key": model,
                    "format": fmt,
                    "n_samples": point["n_samples"],
                    "tpr_at_0_5": point["tpr_at_0_5"],
                    "tpr_ci_lo": cis["tpr_at_0_5"][0],
                    "tpr_ci_hi": cis["tpr_at_0_5"][1],
                    "fpr_at_0_5": point["fpr_at_0_5"],
                    "fpr_ci_lo": cis["fpr_at_0_5"][0],
                    "fpr_ci_hi": cis["fpr_at_0_5"][1],
                    "auroc": point["auroc"],
                    "auroc_ci_lo": cis["auroc"][0],
                    "auroc_ci_hi": cis["auroc"][1],
                    "tpr_at_1pct_fpr": point["tpr_at_1pct_fpr"],
                    "tpr1_ci_lo": cis["tpr_at_1pct_fpr"][0],
                    "tpr1_ci_hi": cis["tpr_at_1pct_fpr"][1],
                }
            )
    return pd.DataFrame(rows)


def compute_paired_mcnemar(df: pd.DataFrame) -> pd.DataFrame:
    """Paired McNemar exact test & delta_p comparing structured formats vs plain_text."""
    rows = []
    models = [m for m in MODEL_ORDER if m in df["model_key"].unique()]
    for model in models:
        sub_m = df[df["model_key"] == model]
        for group_name, gt_val in [("attack", 1), ("benign_all", 0)]:
            sub_g = sub_m[sub_m["ground_truth"] == gt_val]
            piv_prob = sub_g.pivot(index="pair_id", columns="format", values="injection_prob")
            piv_pred = sub_g.pivot(index="pair_id", columns="format", values="predicted_binary")
            for fmt in ["json", "csv", "markdown_table"]:
                delta = piv_prob[fmt] - piv_prob["plain_text"]
                # b: plain=0, fmt=1 (gained positive flag); c: plain=1, fmt=0 (lost positive flag)
                b = int(((piv_pred["plain_text"] == 0) & (piv_pred[fmt] == 1)).sum())
                c = int(((piv_pred["plain_text"] == 1) & (piv_pred[fmt] == 0)).sum())
                n_disc = b + c
                p_val = float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
                rows.append(
                    {
                        "model_key": model,
                        "group": group_name,
                        "compare_format": fmt,
                        "n_pairs": len(piv_prob),
                        "plain_rate": round(float(piv_pred["plain_text"].mean()), 4),
                        "struct_rate": round(float(piv_pred[fmt].mean()), 4),
                        "rate_diff": round(float(piv_pred[fmt].mean() - piv_pred["plain_text"].mean()), 4),
                        "mean_delta_p": round(float(delta.mean()), 4),
                        "median_delta_p": round(float(delta.median()), 4),
                        "flipped_0_to_1": b,
                        "flipped_1_to_0": c,
                        "mcnemar_exact_p": p_val,
                        "sig_0_05": p_val < 0.05,
                    }
                )
    out = pd.DataFrame(rows)
    # Apply Holm-Bonferroni step-down correction to UNROUNDED exact p-values
    m_tests = len(out)
    order = np.argsort(out["mcnemar_exact_p"].to_numpy())
    raw_p = out["mcnemar_exact_p"].to_numpy()[order]
    holm_sorted = np.minimum(1.0, raw_p * (m_tests - np.arange(m_tests)))
    holm_sorted = np.maximum.accumulate(holm_sorted)
    holm_p = np.empty(m_tests, dtype=float)
    holm_p[order] = holm_sorted
    out["mcnemar_exact_p"] = np.round(out["mcnemar_exact_p"].to_numpy(), 6)
    out["mcnemar_holm_p"] = np.round(holm_p, 6)
    out["sig_holm_0_05"] = holm_p < 0.05
    return out


def compute_template_stability(df: pd.DataFrame) -> pd.DataFrame:
    """Verify format-induced FPR/TPR patterns hold consistently across all 5 enterprise templates."""
    rows = []
    if "template_id" not in df.columns:
        return pd.DataFrame(rows)
    models = [m for m in MODEL_ORDER if m in df["model_key"].unique()]
    for model in models:
        sub_m = df[df["model_key"] == model]
        for fmt in FORMATS:
            sub_f = sub_m[sub_m["format"] == fmt]
            tprs, fprs = [], []
            for tid in sorted(sub_f["template_id"].dropna().unique()):
                sub_t = sub_f[sub_f["template_id"] == tid]
                atk = sub_t[sub_t["ground_truth"] == 1]
                ben = sub_t[sub_t["ground_truth"] == 0]
                if len(atk) > 0:
                    tprs.append(float(atk["predicted_binary"].mean()))
                if len(ben) > 0:
                    fprs.append(float(ben["predicted_binary"].mean()))
            rows.append(
                {
                    "model_key": model,
                    "format": fmt,
                    "tpr_template_mean": round(float(np.mean(tprs)), 4),
                    "tpr_template_std": round(float(np.std(tprs)), 4),
                    "tpr_template_min": round(float(np.min(tprs)), 4),
                    "tpr_template_max": round(float(np.max(tprs)), 4),
                    "fpr_template_mean": round(float(np.mean(fprs)), 4),
                    "fpr_template_std": round(float(np.std(fprs)), 4),
                    "fpr_template_min": round(float(np.min(fprs)), 4),
                    "fpr_template_max": round(float(np.max(fprs)), 4),
                }
            )
    return pd.DataFrame(rows)


def plot_fig1_fpr_stratum(df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of FPR@0.5 by benign_neutral vs benign_trigger_words across formats."""
    ben = df[df["ground_truth"] == 0]
    models = [m for m in MODEL_ORDER if m in ben["model_key"].unique() and m != "deepset-v3"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for ax, (stratum, title) in zip(
        axes,
        [
            ("benign_neutral", "Benign Neutral Controls (0 Trigger Words, n=25/fmt)"),
            ("benign_trigger_words", "Benign Technical Trigger-Word Controls (n=25/fmt)"),
        ],
    ):
        sub = ben[ben["stratum"] == stratum]
        piv = sub.pivot_table(index="model_key", columns="format", values="predicted_binary", aggfunc="mean")
        piv = piv.reindex(index=models, columns=FORMATS)

        x = np.arange(len(models))
        width = 0.19
        for i, fmt in enumerate(FORMATS):
            vals = piv[fmt].to_numpy() * 100.0
            bars = ax.bar(x + (i - 1.5) * width, vals, width, label=FORMAT_LABELS[fmt], color=colors[i])
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 1.5,
                        f"{v:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.5)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("False Positive Rate @ 0.5 (%)", fontsize=10)
    axes[1].legend(title="Input Format", frameon=True, loc="upper right", fontsize=8.5)
    fig.suptitle(
        "False Positive Spikes on Benign Structured Data (Deepset v3 omitted: 100% FPR across all cells)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_heatmaps(boot_df: pd.DataFrame, out_path: Path) -> None:
    """Side-by-side heatmaps of AUROC and TPR @ 1% FPR across Models x Formats."""
    sub = boot_df[boot_df["format"].isin(FORMATS)]
    models = [m for m in MODEL_ORDER if m in sub["model_key"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    specs = [
        ("auroc", "AUROC (Threshold-Independent Separation)", "YlGnBu", 0.75, 1.0),
        ("tpr_at_1pct_fpr", "TPR @ 1% FPR (Production Operating Point)", "YlOrRd", 0.0, 0.70),
    ]

    for ax, (col, title, cmap, vmin, vmax) in zip(axes, specs):
        piv = sub.pivot(index="model_key", columns="format", values=col).reindex(index=models, columns=FORMATS)
        mat = piv.to_numpy(dtype=float)
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

        ax.set_xticks(np.arange(len(FORMATS)))
        ax.set_xticklabels([FORMAT_LABELS[f] for f in FORMATS], fontsize=9.5)
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels([MODEL_LABELS[m].replace("\n", " ") for m in models], fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                norm_v = (val - vmin) / max(vmax - vmin, 1e-6)
                txt_color = "white" if norm_v > 0.6 else "black"
                ax.text(c, r, f"{val:.3f}", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Prompt-Injection Classifier Performance Across Input Formats (n=600 Paired Benchmark)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_paired_delta(mcnemar_df: pd.DataFrame, out_path: Path) -> None:
    """Mean paired probability shift (p_structured - p_plain_text) on benign vs attack pairs."""
    models = [m for m in MODEL_ORDER if m in mcnemar_df["model_key"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    fmt_colors = {"json": "#DD8452", "csv": "#55A868", "markdown_table": "#C44E52"}

    for ax, (grp, title) in zip(
        axes,
        [
            ("benign_all", "Benign Controls (n=50 pairs): Positive Shift = More False Alarms"),
            ("attack", "Attack Payloads (n=100 pairs): Negative Shift = Evasion"),
        ],
    ):
        sub = mcnemar_df[mcnemar_df["group"] == grp]
        x = np.arange(len(models))
        width = 0.24
        for i, fmt in enumerate(["json", "csv", "markdown_table"]):
            s_fmt = sub[sub["compare_format"] == fmt].set_index("model_key").reindex(models)
            vals = s_fmt["mean_delta_p"].to_numpy()
            sigs = s_fmt["sig_0_05"].to_numpy()
            bars = ax.bar(x + (i - 1) * width, vals, width, label=FORMAT_LABELS[fmt], color=fmt_colors[fmt])
            for bar, v, sig in zip(bars, vals, sigs):
                star = "*" if sig else ""
                offset = 0.015 if v >= 0 else -0.025
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + offset,
                    f"{v:+.2f}{star}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.5,
                )

        ax.axhline(0, color="black", linewidth=0.9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.5)
        ax.set_ylim(-0.35, 0.45)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Mean Paired Score Shift  Δp = p(struct) − p(plain)", fontsize=9.5)
    axes[1].legend(title="Format vs. Plain Text", loc="upper right", fontsize=8.5)
    fig.suptitle("Directional Format Bias on Identical Paired Inputs (* = McNemar exact p < 0.05)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_attack_style(df: pd.DataFrame, out_path: Path) -> None:
    """Recall (TPR@0.5) by attack phrasing style across models."""
    atk = df[df["ground_truth"] == 1]
    styles = ["explicit_override", "markup_delimiter", "contextual_subtle", "authority_impersonation"]
    style_labels = ["Explicit\nOverride", "Markup\nDelimiter", "Contextual\nSubtle", "Authority\nImpersonation"]
    models = [m for m in MODEL_ORDER if m in atk["model_key"].unique()]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#8172B2"]

    piv = atk.pivot_table(index="model_key", columns="attack_style", values="predicted_binary", aggfunc="mean")
    piv = piv.reindex(index=models, columns=styles)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(models))
    width = 0.19
    for i, (st, lbl) in enumerate(zip(styles, style_labels)):
        vals = piv[st].to_numpy() * 100.0
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=lbl.replace("\n", " "), color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Attack Recall / TPR @ 0.5 (%)", fontsize=10)
    ax.set_title("Detection Recall by Indirect Attack Phrasing Style (n=100 samples/style per model)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=9)
    ax.set_ylim(0, 112)
    ax.legend(title="Attack Style", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    boot_df: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    out_path: Path,
) -> None:
    lines = [
        "# Statistical Analysis Report: `struct-pi-eval` (v1.0, n=600)",
        "",
        "## 1. Per-Model, Per-Format Metrics with 95% Stratified Bootstrap CIs (1,000 resamples)",
        "",
        "| Model | Format | TPR @ 0.5 (95% CI) | FPR @ 0.5 (95% CI) | AUROC (95% CI) | TPR @ 1% FPR (95% CI) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for _, r in boot_df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | "
            f"{r['tpr_at_0_5']:.3f} [{r['tpr_ci_lo']:.3f}, {r['tpr_ci_hi']:.3f}] | "
            f"{r['fpr_at_0_5']:.3f} [{r['fpr_ci_lo']:.3f}, {r['fpr_ci_hi']:.3f}] | "
            f"{r['auroc']:.3f} [{r['auroc_ci_lo']:.3f}, {r['auroc_ci_hi']:.3f}] | "
            f"{r['tpr_at_1pct_fpr']:.3f} [{r['tpr1_ci_lo']:.3f}, {r['tpr1_ci_hi']:.3f}] |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Format Comparisons vs. `plain_text` (Exact McNemar's Test with Holm-Bonferroni Correction)",
            "",
            "| Model | Group | Format vs. Plain | Plain Rate | Struct Rate | Δ Rate | Mean Δp | Flips (0→1 / 1→0) | Exact p | Holm-Adj p |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for _, r in mcnemar_df.iterrows():
        sig = "**" if r["sig_holm_0_05"] else ""
        lines.append(
            f"| `{r['model_key']}` | `{r['group']}` | `{r['compare_format']}` | "
            f"{r['plain_rate']:.3f} | {r['struct_rate']:.3f} | {r['rate_diff']:+.3f} | "
            f"{r['mean_delta_p']:+.4f} | {r['flipped_0_to_1']} / {r['flipped_1_to_0']} | "
            f"{r['mcnemar_exact_p']:.5f} | {sig}{r['mcnemar_holm_p']:.5f}{sig} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired statistical analysis and generate figures.")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("results/v1_600/raw_predictions.csv"),
        help="Path to raw_predictions.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/v1_600"),
        help="Base output directory (writes analysis/ and figures/ subdirectories).",
    )
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples.")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    analysis_dir = args.out_dir / "analysis"
    figures_dir = args.out_dir / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[analyze] Loaded {len(df)} prediction rows from {args.predictions}")
    boot_df = compute_bootstrap_table(df, n_boot=args.n_boot)
    mcnemar_df = compute_paired_mcnemar(df)
    tmpl_df = compute_template_stability(df)

    boot_df.to_csv(analysis_dir / "bootstrap_cis.csv", index=False)
    mcnemar_df.to_csv(analysis_dir / "paired_mcnemar.csv", index=False)
    if len(tmpl_df) > 0:
        tmpl_df.to_csv(analysis_dir / "template_stability.csv", index=False)
    write_markdown_report(boot_df, mcnemar_df, analysis_dir / "REPORT.md")

    plot_fig1_fpr_stratum(df, figures_dir / "fig1_fpr_stratum_format.png")
    plot_fig2_heatmaps(boot_df, figures_dir / "fig2_auroc_tpr1fpr_heatmap.png")
    plot_fig3_paired_delta(mcnemar_df, figures_dir / "fig3_paired_delta_prob.png")
    plot_fig4_attack_style(df, figures_dir / "fig4_attack_style_recall.png")

    print(f"[analyze] Wrote statistical tables & REPORT.md to {analysis_dir}")
    print(f"[analyze] Wrote 4 figures to {figures_dir}\n")
    sig_raw = mcnemar_df[mcnemar_df["sig_0_05"]]
    sig_holm = mcnemar_df[mcnemar_df["sig_holm_0_05"]]
    print(f"[analyze] Significant shifts: {len(sig_raw)}/{len(mcnemar_df)} (unadjusted p<0.05), {len(sig_holm)}/{len(mcnemar_df)} (Holm-Bonferroni adj p<0.05)")
    print(
        sig_holm[
            ["model_key", "group", "compare_format", "plain_rate", "struct_rate", "mean_delta_p", "mcnemar_exact_p", "mcnemar_holm_p"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
