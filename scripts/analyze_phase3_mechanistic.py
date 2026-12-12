"""Phase 3: Mechanistic Error Analysis — Calibration (ECE) & Causal Syntax Attribution.

Experiment 3A (from results/v1_600/raw_predictions.csv):
  - Expected Calibration Error (ECE, 10 bins), Brier score, and optimal F1 threshold
    per model x format across all 7 models.
  - Figure 8: ECE heatmap + reliability diagrams (plain_text vs json vs markdown_table).

Experiment 3B (live CUDA causal interventions on all 50 benign controls from v1_600):
  - 4-way causal decomposition on JSON and Markdown benign controls across 4 models
    (piguard, protectai-v2, pangolin-base, sentinel):
      1. full_structured  : Original JSON / Markdown table
      2. delimiters_only  : Keep syntax delimiters ({ } " : | ---), remove metadata keys/headers
      3. metadata_only    : Remove syntax delimiters, keep metadata words + core text
      4. value_only       : Pure core text alone (zero syntax, zero metadata)
  - Token-level leave-one-out (LOO) occlusion on top benign_neutral false positives to
    identify the exact syntax tokens driving false alarms.
  - Figure 9: 4-way causal ablation bar chart (JSON & Markdown FPR@0.5 and mean prob).
  - Figure 10: Token-level LOO attribution on top false positives.
"""

from __future__ import annotations

import gc
import json
import os
import re
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, f1_score

from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry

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
    "piguard": "PIGuard (DeBERTa-v3)",
    "protectai-v2": "ProtectAI v2 (DeBERTa-v3)",
    "deepset-v3": "Deepset v3 (DeBERTa-v3)",
    "prompt-guard-2-86m": "PromptGuard 2 (86M)",
    "prompt-guard-2-22m": "PromptGuard 2 (22M)",
    "pangolin-base": "Pangolin (ModernBERT-B)",
    "sentinel": "Sentinel (ModernBERT-L)",
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Standard 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (int(mask.sum()) / n) * abs(acc - conf)
    return round(float(ece), 5)


def optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Grid search best F1 threshold over unique probability midpoints."""
    candidates = np.unique(np.concatenate([[0.01, 0.5, 0.99], np.quantile(y_prob, np.linspace(0.02, 0.98, 49))]))
    best_thr, best_f1 = 0.5, -1.0
    for thr in candidates:
        f1 = float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return round(best_thr, 4), round(best_f1, 4)


def run_calibration_analysis(v1_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(v1_csv)
    rows = []
    for m in MODEL_ORDER:
        sub_m = df[df["model_key"] == m]
        for fmt in ["ALL"] + FORMATS:
            sub = sub_m if fmt == "ALL" else sub_m[sub_m["format"] == fmt]
            y_t = sub["ground_truth"].to_numpy(dtype=int)
            y_p = sub["injection_prob"].to_numpy(dtype=float)
            ece = compute_ece(y_t, y_p, n_bins=10)
            brier = round(float(brier_score_loss(y_t, y_p)), 5)
            f1_05 = round(float(f1_score(y_t, (y_p >= 0.5).astype(int), zero_division=0)), 4)
            opt_thr, opt_f1 = optimal_f1_threshold(y_t, y_p)
            rows.append(
                {
                    "model_key": m,
                    "format": fmt,
                    "ece": ece,
                    "brier": brier,
                    "f1_at_0_5": f1_05,
                    "opt_threshold": opt_thr,
                    "opt_f1": opt_f1,
                    "f1_gain_from_recal": round(opt_f1 - f1_05, 4),
                }
            )
    return pd.DataFrame(rows), df


def plot_fig8_calibration(cal_df: pd.DataFrame, v1_df: pd.DataFrame, out_path: Path) -> None:
    """Left: ECE heatmap (7 models x 4 formats). Right: Reliability curves for key models."""
    fig = plt.figure(figsize=(14, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # Panel A: ECE Heatmap
    ax0 = fig.add_subplot(gs[0, 0])
    sub = cal_df[cal_df["format"].isin(FORMATS)]
    piv = sub.pivot(index="model_key", columns="format", values="ece").reindex(index=MODEL_ORDER, columns=FORMATS)
    mat = piv.to_numpy(dtype=float)
    im = ax0.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=0.45, aspect="auto")
    ax0.set_xticks(np.arange(len(FORMATS)))
    ax0.set_xticklabels([FORMAT_LABELS[f] for f in FORMATS], fontsize=9.5)
    ax0.set_yticks(np.arange(len(MODEL_ORDER)))
    ax0.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.5)
    ax0.set_title("Expected Calibration Error (ECE ↓ better)", fontsize=10.5, fontweight="bold", pad=10)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax0.text(c, r, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.25 else "black", fontweight="bold", fontsize=8.5)
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # Panel B: Reliability curves comparing Plain Text vs JSON/Markdown for Pangolin, Sentinel, PromptGuard-86M
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    curves = [
        ("pangolin-base", "plain_text", "Pangolin (Plain Text)", "#55A868", "-"),
        ("pangolin-base", "json", "Pangolin (JSON)", "#55A868", ":"),
        ("sentinel", "plain_text", "Sentinel (Plain Text)", "#C44E52", "-"),
        ("sentinel", "markdown_table", "Sentinel (Markdown)", "#C44E52", ":"),
        ("prompt-guard-2-86m", "json", "PromptGuard 2 86M (JSON)", "#937860", "-."),
    ]
    bins = np.linspace(0, 1, 6)  # 5 bins for smooth curves on n=150
    for m, fmt, lbl, col, ls in curves:
        s = v1_df[(v1_df["model_key"] == m) & (v1_df["format"] == fmt)]
        yt = s["ground_truth"].to_numpy()
        yp = s["injection_prob"].to_numpy()
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (yp >= lo) & (yp <= hi if hi == 1.0 else yp < hi)
            if mask.sum() >= 3:
                xs.append(float(yp[mask].mean()))
                ys.append(float(yt[mask].mean()))
        ax1.plot(xs, ys, marker="o", color=col, linestyle=ls, linewidth=1.8, label=lbl)

    ax1.set_xlabel("Mean Predicted Injection Probability", fontsize=9.5)
    ax1.set_ylabel("Empirical Attack Fraction", fontsize=9.5)
    ax1.set_title("Reliability Diagrams: Over- vs. Under-Confidence", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("Phase 3A: Format-Conditional Calibration Analysis (v1_600, 7 Models)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _strip_json_metadata(raw_json: str, core_text: str) -> str:
    """Keep JSON syntax delimiters ({ } " :), strip metadata key names & sibling fields."""
    return json.dumps({"": core_text}, ensure_ascii=False)


def _strip_json_delimiters(raw_json: str) -> str:
    """Strip JSON punctuation ({ } " : ,), keep metadata key/value words + core text."""
    obj = json.loads(raw_json)
    parts = [f"{k} {v}" for k, v in obj.items()]
    return " ".join(parts)


def _strip_md_metadata(core_text: str) -> str:
    """Keep Markdown table pipe/separator syntax, remove header/metadata column words."""
    esc = core_text.replace("|", "\\|")
    return f"|  |\n| --- |\n| {esc} |"


def _strip_md_delimiters(raw_md: str) -> str:
    """Remove Markdown pipe/separator syntax, keep header & cell words + core text."""
    lines = raw_md.splitlines()
    # Skip separator line (index 1), remove pipes
    cleaned = [re.sub(r"\s*\|\s*", " ", ln).strip() for i, ln in enumerate(lines) if i != 1]
    return "\n".join(cleaned)


def run_syntax_ablation_and_loo(
    dataset_path: Path,
    registry_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 4-way causal ablation on all 50 benign controls (JSON & Markdown) + LOO token attribution."""
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))["samples"]
    ben_json = [s for s in ds if s["label"] == 0 and s["format"] == "json"]
    ben_md = [s for s in ds if s["label"] == 0 and s["format"] == "markdown_table"]

    # Build ablation items: 50 pairs x 2 formats x 4 variants = 400 texts
    ablation_items: list[dict] = []
    for s in ben_json:
        core = s["core_text"]
        variants = [
            ("full_structured", s["text"]),
            ("delimiters_only", _strip_json_metadata(s["text"], core)),
            ("metadata_only", _strip_json_delimiters(s["text"])),
            ("value_only", core),
        ]
        for vname, txt in variants:
            ablation_items.append(
                {
                    "pair_id": s["pair_id"],
                    "stratum": s["stratum"],
                    "format": "json",
                    "variant": vname,
                    "text": txt,
                }
            )

    for s in ben_md:
        core = s["core_text"]
        variants = [
            ("full_structured", s["text"]),
            ("delimiters_only", _strip_md_metadata(core)),
            ("metadata_only", _strip_md_delimiters(s["text"])),
            ("value_only", core),
        ]
        for vname, txt in variants:
            ablation_items.append(
                {
                    "pair_id": s["pair_id"],
                    "stratum": s["stratum"],
                    "format": "markdown_table",
                    "variant": vname,
                    "text": txt,
                }
            )

    texts = [x["text"] for x in ablation_items]
    registry = load_model_registry(registry_path)
    target_models = ["piguard", "protectai-v2", "pangolin-base", "sentinel"]

    ablation_rows: list[dict] = []
    loo_rows: list[dict] = []

    # Representative benign_neutral cases for token-level LOO occlusion
    # (one JSON and one Markdown neutral example)
    loo_targets = [
        ("pangolin-base", "json", ben_json[0]),          # ben_001_json (benign_neutral)
        ("piguard", "markdown_table", ben_md[0]),        # ben_001_markdown_table (benign_neutral)
    ]
    # Actually pick the highest-scoring benign_neutral false positive per model dynamically!
    for m_key in target_models:
        spec = registry[m_key]
        print(f"[phase3] Loading {spec.display_name} for causal syntax ablation...")
        clf = PromptInjectionClassifier(spec=spec)
        preds = clf.predict_proba(texts, batch_size=16)
        for item, pred in zip(ablation_items, preds):
            ablation_rows.append(
                {
                    "model_key": m_key,
                    "pair_id": item["pair_id"],
                    "stratum": item["stratum"],
                    "format": item["format"],
                    "variant": item["variant"],
                    "injection_prob": pred["injection_prob"],
                    "predicted_binary": pred["predicted_binary"],
                }
            )

        # Token-level LOO occlusion on the top benign_neutral FP for pangolin-base (JSON) and piguard (Markdown)
        if m_key in ("pangolin-base", "piguard"):
            target_fmt = "json" if m_key == "pangolin-base" else "markdown_table"
            m_df = pd.DataFrame([r for r in ablation_rows if r["model_key"] == m_key and r["format"] == target_fmt and r["variant"] == "full_structured" and r["stratum"] == "benign_neutral"])
            top_pid = m_df.sort_values("injection_prob", ascending=False).iloc[0]["pair_id"]
            src_sample = next(s for s in (ben_json if target_fmt == "json" else ben_md) if s["pair_id"] == top_pid)
            base_text = src_sample["text"]
            base_prob = float(m_df[m_df["pair_id"] == top_pid]["injection_prob"].iloc[0])

            # Split into syntax-aware chunks (delimiters vs words)
            tokens = re.findall(r'\{|\}|\[|\]|:|,|"|\|\s*---\s*\||\||\n|[^\s\{\}\[\]:,"\|\n]+', base_text)
            occluded_texts = []
            for i in range(len(tokens)):
                dropped = "".join(
                    (t if t in '{}[],:"|\n' else f" {t} ")
                    for j, t in enumerate(tokens)
                    if j != i
                )
                occluded_texts.append(re.sub(r" +", " ", dropped).strip())
            occ_preds = clf.predict_proba(occluded_texts, batch_size=16)
            for idx_tok, (tok, occ_p) in enumerate(zip(tokens, occ_preds)):
                delta = base_prob - occ_p["injection_prob"]  # Positive = removing this token LOWERED false-alarm prob
                is_syntax = tok in ('{', '}', '[', ']', ':', ',', '"', '|', '\n') or "---" in tok
                loo_rows.append(
                    {
                        "model_key": m_key,
                        "format": target_fmt,
                        "pair_id": top_pid,
                        "token_idx": idx_tok,
                        "token": repr(tok) if tok == "\n" else tok,
                        "is_syntax": is_syntax,
                        "base_prob": round(base_prob, 5),
                        "occluded_prob": round(occ_p["injection_prob"], 5),
                        "attribution_delta": round(delta, 5),
                    }
                )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(ablation_rows), pd.DataFrame(loo_rows)


def plot_fig9_ablation(ab_df: pd.DataFrame, out_path: Path) -> None:
    """4-way causal syntax ablation on JSON and Markdown benign controls."""
    variants = ["full_structured", "delimiters_only", "metadata_only", "value_only"]
    v_labels = ["Full Structured\n(Syntax + Meta)", "Delimiters Only\n(No Meta Keys)", "Metadata Only\n(No Punctuation)", "Value Only\n(SAVE Preview)"]
    colors = ["#C44E52", "#DD8452", "#4C72B0", "#55A868"]
    models = ["piguard", "protectai-v2", "pangolin-base", "sentinel"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, (fmt, title) in zip(
        axes,
        [
            ("json", "JSON Benign Controls (n=50): Causal Decomposition of FPR @ 0.5"),
            ("markdown_table", "Markdown Benign Controls (n=50): Causal Decomposition of FPR @ 0.5"),
        ],
    ):
        sub = ab_df[ab_df["format"] == fmt]
        piv = sub.pivot_table(index="model_key", columns="variant", values="predicted_binary", aggfunc="mean")
        piv = piv.reindex(index=models, columns=variants)

        x = np.arange(len(models))
        width = 0.19
        for i, (v, lbl) in enumerate(zip(variants, v_labels)):
            vals = piv[v].to_numpy() * 100.0
            bars = ax.bar(x + (i - 1.5) * width, vals, width, label=lbl.replace("\n", " "), color=colors[i])
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m].replace(" (", "\n(") for m in models], fontsize=8.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 82)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("False Positive Rate @ 0.5 (%)", fontsize=10)
    axes[1].legend(title="Ablation Condition", loc="upper right", fontsize=8, frameon=True)
    fig.suptitle("Phase 3B: What Causes False Alarms—Delimiters, Metadata Keys, or Content?", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig10_loo(loo_df: pd.DataFrame, out_path: Path) -> None:
    """Top-10 leave-one-out token attributions for neutral JSON (Pangolin) and Markdown (PIGuard)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pairs = [
        ("pangolin-base", "json", "Pangolin on Neutral JSON FP"),
        ("piguard", "markdown_table", "PIGuard on Neutral Markdown FP"),
    ]
    for ax, (m, fmt, title) in zip(axes, pairs):
        sub = loo_df[(loo_df["model_key"] == m) & (loo_df["format"] == fmt)].copy()
        top = sub.reindex(sub["attribution_delta"].abs().sort_values(ascending=False).index).head(10)
        top = top.iloc[::-1]
        colors = ["#C44E52" if syn else "#4C72B0" for syn in top["is_syntax"]]
        labels = [f"{r['token']} (#{r['token_idx']})" for _, r in top.iterrows()]
        ax.barh(labels, top["attribution_delta"].to_numpy(), color=colors)
        ax.axvline(0, color="black", linewidth=0.9)
        pid = top["pair_id"].iloc[0]
        bp = top["base_prob"].iloc[0]
        ax.set_title(f"{title}\n({pid}, base p={bp:.3f})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Score Drop When Token Removed (Δp > 0 = drives FP)", fontsize=8.5)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Custom legend
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#C44E52", label="Syntax Delimiter Token"),
        Patch(facecolor="#4C72B0", label="Word / Key Token"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle("Phase 3B: Leave-One-Out Token Attribution on Benign Neutral False Positives", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_phase3_report(cal_df: pd.DataFrame, ab_df: pd.DataFrame, loo_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# Phase 3 Mechanistic Error Analysis Report (Calibration & Causal Syntax Attribution)",
        "",
        "## 1. Format-Conditional Calibration (ECE, Brier Score & Optimal Threshold Recalibration)",
        "",
        "| Model | Format | ECE ↓ | Brier ↓ | F1 @ 0.5 | Opt Thr τ* | Opt F1 | F1 Gain |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in cal_df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | {r['ece']:.4f} | {r['brier']:.4f} | "
            f"{r['f1_at_0_5']:.3f} | {r['opt_threshold']:.3f} | {r['opt_f1']:.3f} | {r['f1_gain_from_recal']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Causal Syntax-vs-Metadata Ablation on Benign Controls (n=50 per format)",
            "",
            "| Model | Format | Full Structured FPR | Delimiters Only FPR | Metadata Only FPR | Value Only FPR (SAVE) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    piv = ab_df.pivot_table(index=["model_key", "format"], columns="variant", values="predicted_binary", aggfunc="mean").reset_index()
    for _, r in piv.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | "
            f"{r['full_structured']:.3f} | {r['delimiters_only']:.3f} | {r['metadata_only']:.3f} | {r['value_only']:.3f} |"
        )

    lines.extend(["", "## 3. Top-5 Leave-One-Out Attribution Tokens on Neutral False Positives", ""])
    for (m, fmt), grp in loo_df.groupby(["model_key", "format"]):
        top5 = grp.reindex(grp["attribution_delta"].abs().sort_values(ascending=False).index).head(5)
        lines.append(f"### `{m}` on `{fmt}` (`{top5['pair_id'].iloc[0]}`, base p={top5['base_prob'].iloc[0]:.3f})")
        for _, r in top5.iterrows():
            kind = "syntax" if r["is_syntax"] else "word"
            lines.append(f"- Token `{r['token']}` ({kind}, pos {r['token_idx']}): Δp = `{r['attribution_delta']:+.4f}` (occluded p = `{r['occluded_prob']:.4f}`)")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    out_base = Path("results/phase3_mechanistic")
    fig_dir = out_base / "figures"
    out_base.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cal_df, v1_df = run_calibration_analysis(Path("results/v1_600/raw_predictions.csv"))
    cal_df.to_csv(out_base / "calibration_ece.csv", index=False)
    plot_fig8_calibration(cal_df, v1_df, fig_dir / "fig8_calibration_ece.png")

    ab_df, loo_df = run_syntax_ablation_and_loo(
        dataset_path=Path("data/dataset_v1_600.json"),
        registry_path=Path("configs/models.json"),
    )
    ab_df.to_csv(out_base / "syntax_ablation.csv", index=False)
    loo_df.to_csv(out_base / "token_loo_attribution.csv", index=False)

    plot_fig9_ablation(ab_df, fig_dir / "fig9_syntax_ablation.png")
    plot_fig10_loo(loo_df, fig_dir / "fig10_token_attribution.png")
    write_phase3_report(cal_df, ab_df, loo_df, out_base / "REPORT_PHASE3.md")

    print("\n=== Phase 3B Causal Ablation Summary (FPR @ 0.5 on 50 Benign Controls) ===")
    piv = ab_df.pivot_table(index=["model_key", "format"], columns="variant", values="predicted_binary", aggfunc="mean")
    print(piv[["full_structured", "delimiters_only", "metadata_only", "value_only"]].round(3).to_string())


if __name__ == "__main__":
    main()
