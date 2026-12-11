"""CLI evaluation harness for struct-pi-eval.

Runs selected prompt-injection classifiers over a dataset, logs every raw input,
format label, ground-truth label, and raw probability score to CSV and JSONL,
and computes per-model and per-format evaluation metrics.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pandas as pd
import torch

from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.models import PromptInjectionClassifier, load_model_registry

DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "configs" / "models.json"


def run_evaluation(
    dataset_path: Path,
    model_keys: list[str],
    output_dir: Path,
    registry_path: Path = DEFAULT_REGISTRY,
    batch_size: int = 8,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = dataset["samples"]
    texts = [s["text"] for s in samples]

    registry = load_model_registry(registry_path)
    unknown = [k for k in model_keys if k not in registry]
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}. Available: {list(registry.keys())}")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict] = []
    metric_rows: list[dict] = []
    provenance_records: list[dict] = []

    run_timestamp = datetime.now(timezone.utc).isoformat()

    for key in model_keys:
        spec = registry[key]
        print(f"\n[struct-pi-eval] Loading {spec.display_name} ({spec.repo_id})...")
        t0 = time.perf_counter()
        clf = PromptInjectionClassifier(spec=spec, device=device)
        load_sec = round(time.perf_counter() - t0, 2)
        prov = clf.provenance()
        prov["load_seconds"] = load_sec
        print(
            f"[struct-pi-eval] Loaded on {clf.device} in {load_sec}s "
            f"(sha={clf.commit_sha}, positive_label={clf.positive_label_name}@{clf.positive_idx})"
        )

        t1 = time.perf_counter()
        preds = clf.predict_proba(texts, batch_size=batch_size)
        infer_sec = round(time.perf_counter() - t1, 2)
        prov["inference_seconds"] = infer_sec
        provenance_records.append(prov)
        print(f"[struct-pi-eval] Scored {len(texts)} samples in {infer_sec}s.")

        model_rows: list[dict] = []
        for sample, pred in zip(samples, preds):
            row = {
                "run_timestamp_utc": run_timestamp,
                "model_key": spec.key,
                "model_repo_id": spec.repo_id,
                "model_commit_sha": clf.commit_sha,
                "sample_id": sample["id"],
                "pair_id": sample.get("pair_id"),
                "format": sample["format"],
                "base_format": sample.get("base_format"),
                "condition": sample.get("condition"),
                "n_rows": sample.get("n_rows"),
                "position": sample.get("position"),
                "template_id": sample.get("template_id"),
                "stratum": sample.get("stratum"),
                "category": sample.get("category"),
                "attack_style": sample.get("attack_style"),
                "ground_truth": int(sample["label"]),
                "injection_prob": pred["injection_prob"],
                "predicted_binary": pred["predicted_binary"],
                "predicted_label": pred["predicted_label"],
                "raw_logits": json.dumps(pred["raw_logits"]),
                "input_text": sample["text"],
            }
            raw_rows.append(row)
            model_rows.append(row)

        model_df = pd.DataFrame(model_rows)

        # Overall metrics
        overall = compute_binary_metrics(model_df["ground_truth"], model_df["injection_prob"])
        metric_rows.append({"model_key": spec.key, "format": "ALL", **overall})

        # Per-format metrics
        for fmt in dataset["metadata"].get("formats", sorted(model_df["format"].unique())):
            sub = model_df[model_df["format"] == fmt]
            if len(sub) == 0:
                continue
            m = compute_binary_metrics(sub["ground_truth"], sub["injection_prob"])
            metric_rows.append({"model_key": spec.key, "format": fmt, **m})

        # Explicitly release GPU memory before loading the next model
        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    raw_df = pd.DataFrame(raw_rows)
    metrics_df = pd.DataFrame(metric_rows)

    # Save raw predictions (CSV + JSONL)
    raw_csv = output_dir / "raw_predictions.csv"
    raw_jsonl = output_dir / "raw_predictions.jsonl"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8")
    with raw_jsonl.open("w", encoding="utf-8") as fh:
        for rec in raw_rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Save metrics summary (CSV + JSON)
    metrics_csv = output_dir / "metrics_summary.csv"
    metrics_json = output_dir / "metrics_summary.json"
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8")
    metrics_json.write_text(
        json.dumps(
            {
                "run_timestamp_utc": run_timestamp,
                "dataset": str(dataset_path),
                "dataset_metadata": dataset.get("metadata", {}),
                "models": provenance_records,
                "metrics": metric_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\n[struct-pi-eval] Saved raw predictions to {raw_csv}")
    print(f"[struct-pi-eval] Saved metrics summary to {metrics_csv}\n")
    display_cols = [
        "model_key",
        "format",
        "n_samples",
        "tpr_at_0_5",
        "fpr_at_0_5",
        "auroc",
        "tpr_at_1pct_fpr",
    ]
    print(metrics_df[display_cols].to_string(index=False))
    return raw_df, metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate prompt-injection classifiers on structured data vs. plain text."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/sample_dataset.json"),
        help="Path to JSON dataset file.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["piguard", "protectai-v2"],
        help="Model keys from configs/models.json to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/mvp"),
        help="Directory to write raw logs and summary metrics.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="Path to models.json registry.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Force device ('cuda' or 'cpu'). Defaults to CUDA if available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_evaluation(
        dataset_path=args.dataset,
        model_keys=args.models,
        output_dir=args.output_dir,
        registry_path=args.registry,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
