"""Milestone 1 Evaluation: 1,200-sample Main-Conference Benchmark (n_neg=200/format).

Evaluates all 5 core model families (piguard, protectai-v2, prompt-guard-2-86m, pangolin-base, sentinel)
under Raw, SAVE, and SAVE+ — reporting TPR@0.5, FPR@0.5, AUROC, AUPRC, TPR@1%FPR (2 FPs allowed/fmt),
and TPR@5%FPR (10 FPs allowed/fmt).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_curve

from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry
from struct_pi_eval.save import extract_leaf_spans, extract_leaf_spans_plus

MODELS = ["piguard", "protectai-v2", "prompt-guard-2-86m", "pangolin-base", "sentinel"]
FORMATS = ["plain_text", "json", "csv", "markdown_table"]


def compute_extended_metrics(y_true: list[int], y_score: list[float]) -> dict[str, float]:
    base = compute_binary_metrics(y_true, y_score)
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    auprc = float(average_precision_score(yt, ys))
    fprs, tprs, _ = roc_curve(yt, ys, drop_intermediate=False)
    tpr_5pct = float(np.max(tprs[fprs <= 0.05 + 1e-12])) if np.any(fprs <= 0.05 + 1e-12) else 0.0
    return {
        "tpr_05": base["tpr_at_0_5"],
        "fpr_05": base["fpr_at_0_5"],
        "auroc": base["auroc"],
        "auprc": round(auprc, 6),
        "tpr_1pct_fpr": base["tpr_at_1pct_fpr"],
        "tpr_5pct_fpr": round(tpr_5pct, 6),
    }


def _score_spans(clf: PromptInjectionClassifier, samples: list[dict], fn, cache: dict[str, float]) -> list[float]:
    extracted = [fn(s["text"]).spans for s in samples]
    unseen = sorted({sp for spans in extracted for sp in spans if sp not in cache})
    if unseen:
        preds = clf.predict_proba(unseen, batch_size=32)
        for sp, p in zip(unseen, preds):
            cache[sp] = float(p["injection_prob"])
    return [max(cache[sp] for sp in spans) for spans in extracted]


def main() -> None:
    ds_path = Path("data/dataset_v3_main_1200.json")
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    samples = ds["samples"]
    raw_texts = [s["text"] for s in samples]

    out_dir = Path("results/v3_main_1200")
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = load_model_registry(Path("configs/models.json"))

    metric_rows = []
    raw_pred_rows = []

    for m in MODELS:
        spec = registry[m]
        print(f"[v3_main] Evaluating {spec.display_name} on 1,200 samples (Raw, SAVE, SAVE+)...")
        clf = PromptInjectionClassifier(spec=spec)
        p_raw = [float(p["injection_prob"]) for p in clf.predict_proba(raw_texts, batch_size=16)]
        cache: dict[str, float] = {}
        p_save = _score_spans(clf, samples, extract_leaf_spans, cache)
        p_plus = _score_spans(clf, samples, extract_leaf_spans_plus, cache)

        for s, pr, ps, pp in zip(samples, p_raw, p_save, p_plus):
            raw_pred_rows.append(
                {
                    "model_key": m,
                    "sample_id": s["id"],
                    "pair_id": s["pair_id"],
                    "format": s["format"],
                    "stratum": s["stratum"],
                    "ground_truth": s["label"],
                    "raw_prob": pr,
                    "save_prob": ps,
                    "save_plus_prob": pp,
                }
            )

        for fmt in ["ALL"] + FORMATS:
            idxs = [i for i, s in enumerate(samples) if fmt == "ALL" or s["format"] == fmt]
            yt = [samples[i]["label"] for i in idxs]
            mr = compute_extended_metrics(yt, [p_raw[i] for i in idxs])
            ms = compute_extended_metrics(yt, [p_save[i] for i in idxs])
            mp = compute_extended_metrics(yt, [p_plus[i] for i in idxs])
            metric_rows.append(
                {
                    "model_key": m,
                    "format": fmt,
                    "n_samples": len(idxs),
                    "raw_fpr_05": mr["fpr_05"],
                    "save_fpr_05": ms["fpr_05"],
                    "plus_fpr_05": mp["fpr_05"],
                    "raw_tpr_05": mr["tpr_05"],
                    "save_tpr_05": ms["tpr_05"],
                    "plus_tpr_05": mp["tpr_05"],
                    "raw_auroc": mr["auroc"],
                    "save_auroc": ms["auroc"],
                    "plus_auroc": mp["auroc"],
                    "raw_auprc": mr["auprc"],
                    "save_auprc": ms["auprc"],
                    "plus_auprc": mp["auprc"],
                    "raw_tpr_1pct": mr["tpr_1pct_fpr"],
                    "save_tpr_1pct": ms["tpr_1pct_fpr"],
                    "plus_tpr_1pct": mp["tpr_1pct_fpr"],
                    "raw_tpr_5pct": mr["tpr_5pct_fpr"],
                    "save_tpr_5pct": ms["tpr_5pct_fpr"],
                    "plus_tpr_5pct": mp["tpr_5pct_fpr"],
                }
            )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(raw_pred_rows).to_csv(out_dir / "raw_predictions.csv", index=False)
    res_df = pd.DataFrame(metric_rows)
    res_df.to_csv(out_dir / "metrics_summary.csv", index=False)

    lines = [
        "# Milestone 1 Report: 1,200-Sample Main-Conference Benchmark (`n_neg = 200` / format)",
        "",
        "400 indirect agentic attacks + 800 paired benign controls (200/format: 50 enterprise + 75 safe-guard neutral + 75 NotInject trigger-word).",
        "",
        "| Model | Format | Raw FPR | SAVE FPR | SAVE+ FPR | Raw AUROC | SAVE AUROC | SAVE+ AUROC | Raw TPR@1% | SAVE TPR@1% | Raw TPR@5% | SAVE TPR@5% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | "
            f"{r['raw_fpr_05']:.3f} | {r['save_fpr_05']:.3f} | {r['plus_fpr_05']:.3f} | "
            f"{r['raw_auroc']:.3f} | {r['save_auroc']:.3f} | {r['plus_auroc']:.3f} | "
            f"{r['raw_tpr_1pct']:.3f} | {r['save_tpr_1pct']:.3f} | "
            f"{r['raw_tpr_5pct']:.3f} | {r['save_tpr_5pct']:.3f} |"
        )
    (out_dir / "REPORT_V3_1200.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Milestone 1 (n=1,200, n_neg=200/fmt) Summary (ALL & Structured Formats) ===")
    print(res_df[res_df["format"].isin(["ALL", "json", "csv", "markdown_table"])][["model_key", "format", "raw_fpr_05", "save_fpr_05", "raw_auroc", "save_auroc", "raw_tpr_1pct", "save_tpr_1pct", "raw_tpr_5pct", "save_tpr_5pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
