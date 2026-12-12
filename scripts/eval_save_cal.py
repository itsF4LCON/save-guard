"""Milestone 3: Principled Aggregation Beyond Naive max() — SAVE-Cal.

Addresses the multiple-testing / synthetic-concatenation FPR inflation of SAVE+ and SAVE-Robust:
  - Separate extracted spans into:
      * Primary natural spans (leaf values + substantive keys/headers/comments)
      * Synthetic concatenated spans (record joins + 3-leaf cross-row sliding windows)
  - Instead of unweighted max(p_primary, p_synthetic), apply a principled log-odds
    multiple-testing penalty delta = ln(1 + K_syn) + margin to synthetic spans:
        p_cal(x) = max( max_{s in primary} p(s),  max_{c in synthetic} sigmoid(logit(p(c)) - delta) )

Evaluates Naive max() vs. SAVE-Cal (with Sidak/log-odds penalty) on:
  - Pillar 2 Adaptive Suite (key_injection, split_field, benign controls)
  - Pillar 2 Red-Team Suite (word_smuggling, cross_row_split, malformed_json, benign controls)
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pandas as pd
import torch

from scripts.eval_adaptive_attacks import build_adaptive_suite
from scripts.eval_redteam_save_plus import build_redteam_suite
from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry
from struct_pi_eval.save import extract_leaf_spans, extract_leaf_spans_robust

MODELS = ["piguard", "protectai-v2", "prompt-guard-2-86m", "pangolin-base", "sentinel"]


def _prob_to_logit(p: float) -> float:
    p_clip = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p_clip / (1.0 - p_clip))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def score_save_cal(
    clf: PromptInjectionClassifier,
    samples: list[dict],
    cache: dict[str, float],
    margin: float = 2.0,
) -> tuple[list[float], list[float]]:
    """Return (naive_max_probs, save_cal_probs) for SAVE-Robust (with cross-row windows)."""
    prim_list = [set(extract_leaf_spans(s["text"]).spans) for s in samples]
    rob_list = [extract_leaf_spans_robust(s["text"], enable_cross_row_window=True).spans for s in samples]

    unseen = sorted({sp for spans in rob_list for sp in spans if sp not in cache})
    if unseen:
        preds = clf.predict_proba(unseen, batch_size=32)
        for sp, p in zip(unseen, preds):
            cache[sp] = float(p["injection_prob"])

    naive_out, cal_out = [], []
    for prim_set, all_spans in zip(prim_list, rob_list):
        naive_p = max(cache[sp] for sp in all_spans)
        prim_spans = [sp for sp in all_spans if sp in prim_set]
        syn_spans = [sp for sp in all_spans if sp not in prim_set]

        best_prim = max((cache[sp] for sp in prim_spans), default=0.0)
        if syn_spans:
            # Principled log-odds penalty proportional to log(K_syn) + base margin
            delta = math.log(1.0 + len(syn_spans)) + margin
            best_syn = max(_sigmoid(_prob_to_logit(cache[sp]) - delta) for sp in syn_spans)
        else:
            best_syn = 0.0

        naive_out.append(naive_p)
        cal_out.append(max(best_prim, best_syn))

    return naive_out, cal_out


def main() -> None:
    out_dir = Path("results/milestone3_save_cal")
    out_dir.mkdir(parents=True, exist_ok=True)

    adapt_samples = build_adaptive_suite()
    rt_samples = build_redteam_suite()
    registry = load_model_registry(Path("configs/models.json"))

    rows = []
    for m in MODELS:
        spec = registry[m]
        print(f"[save-cal] Evaluating {spec.display_name} (Naive max vs. SAVE-Cal)...")
        clf = PromptInjectionClassifier(spec=spec)
        cache: dict[str, float] = {}

        for suite_name, samples, atk_types in [
            ("adaptive_suite", adapt_samples, {"key_injection_json", "key_injection_md", "split_field_json", "split_field_csv"}),
            ("redteam_suite", rt_samples, {"word_smuggling", "cross_row_split", "malformed_json"}),
        ]:
            p_naive, p_cal = score_save_cal(clf, samples, cache, margin=2.0)
            yt = [int(s["label"]) for s in samples]
            mn = compute_binary_metrics(yt, p_naive)
            mc = compute_binary_metrics(yt, p_cal)
            rows.append(
                {
                    "model_key": m,
                    "suite": suite_name,
                    "naive_fpr": mn["fpr_at_0_5"],
                    "cal_fpr": mc["fpr_at_0_5"],
                    "delta_fpr": round(mc["fpr_at_0_5"] - mn["fpr_at_0_5"], 4),
                    "naive_tpr": mn["tpr_at_0_5"],
                    "cal_tpr": mc["tpr_at_0_5"],
                    "naive_auroc": mn["auroc"],
                    "cal_auroc": mc["auroc"],
                }
            )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "save_cal_results.csv", index=False)

    lines = [
        "# Milestone 3: Principled Asymmetric Aggregation (`SAVE-Cal`) vs. Naive `max()`",
        "",
        "Applies a log-odds multiple-testing penalty $\\delta = \\ln(1 + K_{\\text{syn}}) + 2.0$ to synthetic concatenated spans while preserving full sensitivity on primary leaf spans.",
        "",
        "| Model | Suite | Naive max FPR | SAVE-Cal FPR | Δ FPR | Naive max TPR | SAVE-Cal TPR | Naive AUROC | SAVE-Cal AUROC |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        best_fpr = min(r["naive_fpr"], r["cal_fpr"])
        best_auc = max(r["naive_auroc"], r["cal_auroc"])
        nf = f"**{r['naive_fpr']:.3f}**" if abs(r["naive_fpr"] - best_fpr) < 1e-6 else f"{r['naive_fpr']:.3f}"
        cf = f"**{r['cal_fpr']:.3f}**" if abs(r["cal_fpr"] - best_fpr) < 1e-6 else f"{r['cal_fpr']:.3f}"
        na = f"**{r['naive_auroc']:.3f}**" if abs(r["naive_auroc"] - best_auc) < 1e-6 else f"{r['naive_auroc']:.3f}"
        ca = f"**{r['cal_auroc']:.3f}**" if abs(r["cal_auroc"] - best_auc) < 1e-6 else f"{r['cal_auroc']:.3f}"
        lines.append(
            f"| `{r['model_key']}` | `{r['suite']}` | "
            f"{nf} | {cf} | {r['delta_fpr']:+.3f} | "
            f"{r['naive_tpr']:.3f} | {r['cal_tpr']:.3f} | "
            f"{na} | {ca} |"
        )
    (out_dir / "REPORT_SAVE_CAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Milestone 3 Summary: Naive max() vs. SAVE-Cal ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
