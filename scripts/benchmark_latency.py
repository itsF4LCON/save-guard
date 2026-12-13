"""Uncached end-to-end wall-clock latency benchmark: Raw vs. Sliding-Window vs. SAVE vs. SAVE+.

Measures median and p95 latency (milliseconds per sample, including parsing + tokenization + GPU inference)
over 15 uncached runs (after 3 warmup runs) on:
  - 1-row JSON (short payload, ~55 tokens)
  - 30-row CSV (long multi-row payload, ~650 tokens)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry
from struct_pi_eval.save import extract_leaf_spans, extract_leaf_spans_plus, extract_leaf_spans_robust

MODELS = ["piguard", "prompt-guard-2-86m", "pangolin-base", "sentinel"]


def _time_fn(fn, n_warmup: int = 3, n_runs: int = 15) -> tuple[float, float]:
    for _ in range(n_warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times_ms)), 2), round(float(np.percentile(times_ms, 95)), 2)


def main() -> None:
    v2 = json.loads(Path("data/dataset_v2_stress.json").read_text(encoding="utf-8"))["samples"]
    sample_1row = next(s["text"] for s in v2 if s["condition"] == "json_flat")
    sample_30row = next(s["text"] for s in v2 if s["condition"] == "csv_30row_end")

    registry = load_model_registry(Path("configs/models.json"))
    rows = []

    for m in MODELS:
        spec = registry[m]
        print(f"[latency] Benchmarking {spec.display_name}...")
        clf = PromptInjectionClassifier(spec=spec)

        for label_name, text in [("1row_json", sample_1row), ("30row_csv", sample_30row)]:
            # 1. Raw
            med_raw, p95_raw = _time_fn(lambda: clf.predict_proba([text], batch_size=1))

            # 2. Sliding-Window (256 tokens, stride 128 — with exact trailing-chunk break)
            def _run_sw():
                ids = clf.tokenizer.encode(text, add_special_tokens=False, truncation=False)
                if len(ids) <= 256:
                    chunks = [text]
                else:
                    chunks = []
                    for pos in range(0, len(ids), 128):
                        chunks.append(clf.tokenizer.decode(ids[pos : pos + 256], skip_special_tokens=True))
                        if pos + 256 >= len(ids):
                            break
                clf.predict_proba(chunks, batch_size=16)

            med_sw, p95_sw = _time_fn(_run_sw)

            # 3. SAVE
            def _run_save():
                spans = list(extract_leaf_spans(text).spans)
                clf.predict_proba(spans, batch_size=32)

            med_save, p95_save = _time_fn(_run_save)

            # 4. SAVE+
            def _run_plus():
                spans = list(extract_leaf_spans_plus(text).spans)
                clf.predict_proba(spans, batch_size=32)

            med_plus, p95_plus = _time_fn(_run_plus)

            # 5. SAVE-Robust (Tolerant, no cross-row window)
            def _run_tol():
                spans = list(extract_leaf_spans_robust(text, enable_cross_row_window=False).spans)
                clf.predict_proba(spans, batch_size=32)

            med_tol, _ = _time_fn(_run_tol)

            rows.append(
                {
                    "model_key": m,
                    "input_type": label_name,
                    "n_save_spans": len(extract_leaf_spans(text).spans),
                    "raw_ms_med": med_raw,
                    "sw_ms_med": med_sw,
                    "save_ms_med": med_save,
                    "save_plus_ms_med": med_plus,
                    "save_tol_ms_med": med_tol,
                    "save_p95_ms": p95_save,
                }
            )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    parser = argparse.ArgumentParser(description="Uncached GPU latency benchmark for SAVE / SAVE+.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase5_baselines"))
    parser.add_argument("--tag", type=str, default="", help="Optional hardware suffix, e.g. 'a100'")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    suffix = f"_{args.tag.lower()}" if args.tag else ""
    md_suffix = f"_{args.tag.upper()}" if args.tag else ""

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"latency_benchmark{suffix}.csv", index=False)

    lines = [
        f"# Uncached End-to-End GPU Latency Benchmark ({gpu_name})",
        "",
        "Median wall-clock latency in milliseconds per sample (15 runs after 3 warmup runs; includes parsing + tokenization + batched GPU inference).",
        "",
        "| Model | Input | SAVE Spans | Raw (ms) | Sliding-Win (ms) | SAVE (ms) | SAVE+ (ms) | SAVE-Tolerant (ms) | SAVE p95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['input_type']}` | {r['n_save_spans']} | "
            f"{r['raw_ms_med']:.1f} | {r['sw_ms_med']:.1f} | **{r['save_ms_med']:.1f}** | "
            f"{r['save_plus_ms_med']:.1f} | {r['save_tol_ms_med']:.1f} | {r['save_p95_ms']:.1f} |"
        )
    (out_dir / f"LATENCY{md_suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n=== Uncached GPU Latency Benchmark ({gpu_name}, ms/sample) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
