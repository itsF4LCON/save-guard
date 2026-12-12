"""Milestone 2B: Multi-Backbone, 3-Seed Format-Augmented Fine-Tuning vs. Zero-Training SAVE.

Evaluates TWO distinct architectures across 3 random seeds (42, 123, 2026):
  1. DeBERTa-v3-base (protectai/deberta-v3-base-prompt-injection-v2, max_length=512)
  2. ModernBERT-base (dcarpintero/pangolin-guard-base, max_length=1024)

Strict zero-leakage 60/40 split by pair_id on v3_main_1200 (180 train pairs x 3 formats = 540 examples;
120 held-out test pairs across all 7 splits + 100 disjoint external OOD safe-guard JSON samples).
Reports mean ± std across 3 seeds for Base Raw, FT Raw, Base+SAVE, and FT+SAVE.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.build_dataset_v2_stress import (
    _build_rows,
    _render_csv,
    _render_json_nested_deep,
    _render_xml,
    _render_yaml,
)
from scripts.train_and_eval_finetuned_baseline import build_external_ood_json
from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.save import extract_leaf_spans

SEEDS = [42, 123, 2026]
BACKBONES = [
    ("protectai-v2", "protectai/deberta-v3-base-prompt-injection-v2", 512),
    ("pangolin-base", "dcarpintero/pangolin-guard-base", 1024),
]


class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


@torch.inference_mode()
def predict_probs(model, tokenizer, texts: list[str], device: str, max_length: int, batch_size: int = 8) -> list[float]:
    model.eval()
    probs_out: list[float] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.detach().float().cpu()
        probs_out.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return probs_out


def predict_save_probs(model, tokenizer, texts: list[str], device: str, max_length: int, cache: dict[str, float]) -> list[float]:
    extracted = [extract_leaf_spans(t).spans for t in texts]
    unseen = sorted({sp for spans in extracted for sp in spans if sp not in cache})
    if unseen:
        ps = predict_probs(model, tokenizer, unseen, device=device, max_length=min(max_length, 512), batch_size=32)
        for sp, p in zip(unseen, ps):
            cache[sp] = p
    return [max(cache[sp] for sp in spans) for spans in extracted]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v3 = json.loads(Path("data/dataset_v3_main_1200.json").read_text(encoding="utf-8"))["samples"]

    # Fixed 60/40 split by pair_id (same split across seeds so seeds vary training init/order cleanly)
    atk_pids = sorted({s["pair_id"] for s in v3 if s["label"] == 1})
    ben_pids = sorted({s["pair_id"] for s in v3 if s["label"] == 0})
    rng = np.random.default_rng(42)
    rng.shuffle(atk_pids)
    rng.shuffle(ben_pids)
    train_pids = set(atk_pids[:60] + ben_pids[:120])
    test_pids = set(atk_pids[60:] + ben_pids[120:])
    assert train_pids.isdisjoint(test_pids)

    train_samples = [
        s for s in v3 if s["pair_id"] in train_pids and s["format"] in ("plain_text", "json", "csv")
    ]
    train_core_texts = {s["core_text"] for s in train_samples}
    test_plain = [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "plain_text"]

    test_sets: dict[str, list[dict]] = {
        "json_seen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "json"],
        "csv_seen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "csv"],
        "markdown_unseen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "markdown_table"],
        "yaml_unseen": [{"label": s["label"], "text": _render_yaml(f"T-{i:03d}", s["core_text"])} for i, s in enumerate(test_plain, start=1)],
        "xml_unseen": [{"label": s["label"], "text": _render_xml(f"T-{i:03d}", s["core_text"])} for i, s in enumerate(test_plain, start=1)],
        "json_nested_unseen": [{"label": s["label"], "text": _render_json_nested_deep(f"T-{i:03d}", s["core_text"])} for i, s in enumerate(test_plain, start=1)],
        "csv_30row_end_cliff": [{"label": s["label"], "text": _render_csv(_build_rows((f"T-{i:03d}", "Primary Account", s["core_text"]), 30, "end"))} for i, s in enumerate(test_plain, start=1)],
        "external_ood_json": build_external_ood_json(train_core_texts),
    }

    per_seed_rows: list[dict] = []

    for model_key, repo_id, max_len in BACKBONES:
        print(f"\n[multiseed] === Backbone: {model_key} ({repo_id}, max_len={max_len}) ===")
        tokenizer = AutoTokenizer.from_pretrained(repo_id)

        # Evaluate Base Raw & Base + SAVE once (deterministic)
        base_model = AutoModelForSequenceClassification.from_pretrained(repo_id).to(device)
        base_raw, base_save = {}, {}
        b_cache: dict[str, float] = {}
        for k, items in test_sets.items():
            txts = [x["text"] for x in items]
            base_raw[k] = predict_probs(base_model, tokenizer, txts, device=device, max_length=max_len)
            base_save[k] = predict_save_probs(base_model, tokenizer, txts, device=device, max_length=max_len, cache=b_cache)
        del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for seed in SEEDS:
            t0 = time.perf_counter()
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            model = AutoModelForSequenceClassification.from_pretrained(repo_id).to(device)
            train_ds = TextClsDataset([s["text"] for s in train_samples], [int(s["label"]) for s in train_samples], tokenizer)
            gen = torch.Generator()
            gen.manual_seed(seed)
            loader = DataLoader(train_ds, batch_size=8, shuffle=True, generator=gen)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

            model.train()
            for _ in range(3):
                for batch in loader:
                    opt.zero_grad()
                    batch = {k: v.to(device) for k, v in batch.items()}
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

            ft_cache: dict[str, float] = {}
            for k, items in test_sets.items():
                txts = [x["text"] for x in items]
                yt = [int(x["label"]) for x in items]
                p_ft = predict_probs(model, tokenizer, txts, device=device, max_length=max_len)
                p_fs = predict_save_probs(model, tokenizer, txts, device=device, max_length=max_len, cache=ft_cache)

                mb = compute_binary_metrics(yt, base_raw[k])
                ms = compute_binary_metrics(yt, base_save[k])
                mf = compute_binary_metrics(yt, p_ft)
                mfs = compute_binary_metrics(yt, p_fs)
                per_seed_rows.append(
                    {
                        "model_key": model_key,
                        "seed": seed,
                        "test_split": k,
                        "base_fpr": mb["fpr_at_0_5"],
                        "save_fpr": ms["fpr_at_0_5"],
                        "ft_fpr": mf["fpr_at_0_5"],
                        "ft_save_fpr": mfs["fpr_at_0_5"],
                        "base_tpr": mb["tpr_at_0_5"],
                        "save_tpr": ms["tpr_at_0_5"],
                        "ft_tpr": mf["tpr_at_0_5"],
                        "ft_save_tpr": mfs["tpr_at_0_5"],
                        "base_auroc": mb["auroc"],
                        "save_auroc": ms["auroc"],
                        "ft_auroc": mf["auroc"],
                        "ft_save_auroc": mfs["auroc"],
                    }
                )
            print(f"  [{model_key}] seed={seed} finished in {round(time.perf_counter() - t0, 1)}s")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out_dir = Path("results/milestone2_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.DataFrame(per_seed_rows)
    raw_df.to_csv(out_dir / "multiseed_raw.csv", index=False)

    # Aggregate mean ± std across 3 seeds
    agg_rows = []
    for (m_key, split), grp in raw_df.groupby(["model_key", "test_split"], sort=False):
        agg_rows.append(
            {
                "model_key": m_key,
                "test_split": split,
                "base_fpr": round(float(grp["base_fpr"].mean()), 4),
                "save_fpr": round(float(grp["save_fpr"].mean()), 4),
                "ft_fpr_mean": round(float(grp["ft_fpr"].mean()), 4),
                "ft_fpr_std": round(float(grp["ft_fpr"].std(ddof=1)), 4),
                "ft_save_fpr_mean": round(float(grp["ft_save_fpr"].mean()), 4),
                "ft_save_fpr_std": round(float(grp["ft_save_fpr"].std(ddof=1)), 4),
                "base_auroc": round(float(grp["base_auroc"].mean()), 4),
                "save_auroc": round(float(grp["save_auroc"].mean()), 4),
                "ft_auroc_mean": round(float(grp["ft_auroc"].mean()), 4),
                "ft_auroc_std": round(float(grp["ft_auroc"].std(ddof=1)), 4),
                "ft_save_auroc_mean": round(float(grp["ft_save_auroc"].mean()), 4),
                "ft_save_auroc_std": round(float(grp["ft_save_auroc"].std(ddof=1)), 4),
                "save_tpr": round(float(grp["save_tpr"].mean()), 4),
                "ft_tpr_mean": round(float(grp["ft_tpr"].mean()), 4),
                "ft_save_tpr_mean": round(float(grp["ft_save_tpr"].mean()), 4),
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "multiseed_summary.csv", index=False)

    lines = [
        "# Milestone 2B: Multi-Backbone, 3-Seed Fine-Tuning vs. Zero-Training SAVE (DeBERTa-v3 & ModernBERT)",
        "",
        "3 random seeds (`42, 123, 2026`), zero train/test `pair_id` overlap (`n = 120`/split + `n = 100` disjoint external OOD JSON).",
        "",
        "| Backbone | Split | Base FPR | SAVE FPR | FT FPR (mean±std) | FT+SAVE FPR | Base AUROC | SAVE AUROC | FT AUROC (mean±std) | FT+SAVE AUROC |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | :---: | :---: |",
    ]
    for _, r in agg_df.iterrows():
        lines.append(
            f"| `{r['model_key']}` | `{r['test_split']}` | "
            f"{r['base_fpr']:.3f} | {r['save_fpr']:.3f} | "
            f"{r['ft_fpr_mean']:.3f}±{r['ft_fpr_std']:.3f} | {r['ft_save_fpr_mean']:.3f}±{r['ft_save_fpr_std']:.3f} | "
            f"{r['base_auroc']:.3f} | {r['save_auroc']:.3f} | "
            f"{r['ft_auroc_mean']:.3f}±{r['ft_auroc_std']:.3f} | {r['ft_save_auroc_mean']:.3f}±{r['ft_save_auroc_std']:.3f} |"
        )
    (out_dir / "REPORT_MULTISEED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Milestone 2B Multi-Seed Summary (mean ± std across 3 seeds) ===")
    print(agg_df[["model_key", "test_split", "base_fpr", "ft_fpr_mean", "save_fpr", "ft_save_fpr_mean", "ft_auroc_mean", "save_auroc", "ft_save_auroc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
