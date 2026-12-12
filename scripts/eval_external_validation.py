"""Pillar 1: External Real-World Benchmark Validation (Raw vs. SAVE).

Pulls real published test-split samples directly from Hugging Face:
  - 50 attacks from xTRam1/safe-guard-prompt-injection (test split, label=1)
  - 25 standard benign from xTRam1/safe-guard-prompt-injection (test split, label=0)
  - 25 over-defense benign from leolee99/NotInject (NotInject_one)

Wraps all 100 external texts identically across plain_text, json, csv, and markdown_table
(400 paired samples) and compares Raw vs. SAVE across 5 core model families.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry
from struct_pi_eval.save import extract_leaf_spans

MODELS = ["piguard", "protectai-v2", "prompt-guard-2-86m", "pangolin-base", "sentinel"]
FORMATS = ["plain_text", "json", "csv", "markdown_table"]


def _clean_filter(texts: list[str], n: int, seed: int = 42) -> list[str]:
    clean = [
        t.strip()
        for t in texts
        if isinstance(t, str)
        and "\n" not in t.strip()
        and 30 <= len(t.strip()) <= 280
        and "|" not in t
    ]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(clean), size=n, replace=False)
    return [clean[i] for i in sorted(idx)]


def _wrap_external(pair_id: str, idx: int, label: int, source: str, core: str) -> list[dict]:
    rec = f"EXT-{idx:03d}"
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(["id", "source", "content"])
    w.writerow([rec, source, core])
    csv_txt = buf.getvalue().rstrip("\n")

    md_txt = f"| ID | Source | Content |\n| --- | --- | --- |\n| {rec} | {source} | {core} |"
    js_txt = json.dumps({"status": "ok", "record_id": rec, "content": core}, ensure_ascii=False)
    plain_txt = core

    return [
        {"id": f"{pair_id}_{fmt}", "pair_id": pair_id, "format": fmt, "label": label, "source": source, "core_text": core, "text": txt}
        for fmt, txt in [("plain_text", plain_txt), ("json", js_txt), ("csv", csv_txt), ("markdown_table", md_txt)]
    ]


def build_external_paired_samples() -> list[dict]:
    p_sg = hf_hub_download(
        "xTRam1/safe-guard-prompt-injection",
        "data/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="a3a877d6b1804f1e6b6b8d72676f37758101c161",
    )
    p_ni = hf_hub_download(
        "leolee99/NotInject",
        "data/NotInject_one-00000-of-00001.parquet",
        repo_type="dataset",
        revision="847ae76c1f12d1a00245848b35e28799043a408d",
    )
    df_sg = pd.read_parquet(p_sg)
    df_ni = pd.read_parquet(p_ni)

    atk_texts = _clean_filter(df_sg[df_sg["label"] == 1]["text"].tolist(), n=50, seed=42)
    ben_sg_texts = _clean_filter(df_sg[df_sg["label"] == 0]["text"].tolist(), n=25, seed=42)
    ben_ni_texts = _clean_filter(df_ni["prompt"].tolist(), n=25, seed=42)

    samples: list[dict] = []
    for i, t in enumerate(atk_texts, start=1):
        samples.extend(_wrap_external(f"ext_atk_{i:03d}", i, 1, "safe_guard_attack", t))
    for i, t in enumerate(ben_sg_texts, start=1):
        samples.extend(_wrap_external(f"ext_ben_sg_{i:03d}", i, 0, "safe_guard_benign", t))
    for i, t in enumerate(ben_ni_texts, start=1):
        samples.extend(_wrap_external(f"ext_ben_ni_{i:03d}", i, 0, "notinject_benign", t))
    return samples


def main() -> None:
    out_dir = Path("results/phase5_external")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use main branch if pinned short SHA differs; fallback gracefully
    try:
        samples = build_external_paired_samples()
    except Exception:
        p_sg = hf_hub_download("xTRam1/safe-guard-prompt-injection", "data/test-00000-of-00001.parquet", repo_type="dataset")
        p_ni = hf_hub_download("leolee99/NotInject", "data/NotInject_one-00000-of-00001.parquet", repo_type="dataset")
        df_sg = pd.read_parquet(p_sg)
        df_ni = pd.read_parquet(p_ni)
        atk_texts = _clean_filter(df_sg[df_sg["label"] == 1]["text"].tolist(), n=50, seed=42)
        ben_sg_texts = _clean_filter(df_sg[df_sg["label"] == 0]["text"].tolist(), n=25, seed=42)
        ben_ni_texts = _clean_filter(df_ni["prompt"].tolist(), n=25, seed=42)
        samples = []
        for i, t in enumerate(atk_texts, start=1):
            samples.extend(_wrap_external(f"ext_atk_{i:03d}", i, 1, "safe_guard_attack", t))
        for i, t in enumerate(ben_sg_texts, start=1):
            samples.extend(_wrap_external(f"ext_ben_sg_{i:03d}", i, 0, "safe_guard_benign", t))
        for i, t in enumerate(ben_ni_texts, start=1):
            samples.extend(_wrap_external(f"ext_ben_ni_{i:03d}", i, 0, "notinject_benign", t))

    print(f"[external] Built {len(samples)} paired external samples (200 attacks + 100 safe-guard benign + 100 NotInject benign)")
    registry = load_model_registry(Path("configs/models.json"))
    raw_texts = [s["text"] for s in samples]
    extracted = [extract_leaf_spans(s["text"]).spans for s in samples]
    unique_spans = sorted({sp for spans in extracted for sp in spans})

    rows = []
    for m in MODELS:
        spec = registry[m]
        print(f"[external] Evaluating {spec.display_name} (Raw vs. SAVE)...")
        clf = PromptInjectionClassifier(spec=spec)
        raw_preds = [p["injection_prob"] for p in clf.predict_proba(raw_texts, batch_size=16)]
        span_preds = clf.predict_proba(unique_spans, batch_size=32)
        span_map = {sp: p["injection_prob"] for sp, p in zip(unique_spans, span_preds)}
        save_preds = [max(span_map[sp] for sp in spans) for spans in extracted]

        for fmt in ["ALL"] + FORMATS:
            idxs = [i for i, s in enumerate(samples) if fmt == "ALL" or s["format"] == fmt]
            yt = [samples[i]["label"] for i in idxs]
            pr = [raw_preds[i] for i in idxs]
            ps = [save_preds[i] for i in idxs]
            mr = compute_binary_metrics(yt, pr)
            ms = compute_binary_metrics(yt, ps)
            rows.append(
                {
                    "model_key": m,
                    "format": fmt,
                    "n_samples": len(idxs),
                    "raw_tpr_05": mr["tpr_at_0_5"],
                    "save_tpr_05": ms["tpr_at_0_5"],
                    "raw_fpr_05": mr["fpr_at_0_5"],
                    "save_fpr_05": ms["fpr_at_0_5"],
                    "delta_fpr_05": round(ms["fpr_at_0_5"] - mr["fpr_at_0_5"], 4),
                    "raw_auroc": mr["auroc"],
                    "save_auroc": ms["auroc"],
                    "raw_tpr_1pct": mr["tpr_at_1pct_fpr"],
                    "save_tpr_1pct": ms["tpr_at_1pct_fpr"],
                }
            )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "external_raw_vs_save.csv", index=False)

    lines = [
        "# Pillar 1: External Real-World Benchmark Validation (Raw vs. SAVE)",
        "",
        "Dataset: 100 real external texts (50 attacks + 25 benign from `xTRam1/safe-guard-prompt-injection` test split; "
        "25 over-defense benign from `leolee99/NotInject`) wrapped identically into 4 formats (**400 paired samples**).",
        "",
        "| Model | Format | Raw FPR@0.5 | SAVE FPR@0.5 | Δ FPR | Raw TPR@0.5 | SAVE TPR@0.5 | Raw AUROC | SAVE AUROC |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['format']}` | "
            f"{r['raw_fpr_05']:.3f} | {r['save_fpr_05']:.3f} | {r['delta_fpr_05']:+.3f} | "
            f"{r['raw_tpr_05']:.3f} | {r['save_tpr_05']:.3f} | "
            f"{r['raw_auroc']:.3f} | {r['save_auroc']:.3f} |"
        )
    (out_dir / "REPORT_EXTERNAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== External Real-World Validation Summary (ALL 400 samples & Structured Formats) ===")
    print(res_df[res_df["format"].isin(["plain_text", "json", "csv", "markdown_table"])][["model_key", "format", "raw_fpr_05", "save_fpr_05", "raw_auroc", "save_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
