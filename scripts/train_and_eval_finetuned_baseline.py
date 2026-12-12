"""Milestone 2: Learned Baseline — Format-Augmented Fine-Tuning vs. Zero-Training SAVE.

Strict zero-leakage split by pair_id on v3_main_1200 (300 pairs total):
  - Train split (60% = 180 pairs: 60 attacks + 120 benign) using ONLY {plain_text, json, csv} = 540 examples.
  - Held-out Test split (40% = 120 unseen pairs: 40 attacks + 80 benign):
      * In-distribution structured: json, csv
      * Zero-shot unseen format: markdown_table
      * Zero-shot unseen stress (from v2_stress, strictly filtered to held-out pair_ids!):
        yaml, xml, json_nested_deep, csv_30row_end

Compares:
  1. Base ProtectAI v2 (Raw)
  2. Format-Fine-Tuned ProtectAI v2 (Raw, trained on JSON+CSV)
  3. Base ProtectAI v2 + Zero-Training SAVE (0 gradient steps!)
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

from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.save import extract_leaf_spans

REPO_ID = "protectai/deberta-v3-base-prompt-injection-v2"


class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 512):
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
def predict_probs(model, tokenizer, texts: list[str], device: str, batch_size: int = 16) -> list[float]:
    model.eval()
    probs_out: list[float] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.detach().float().cpu()
        p = torch.softmax(logits, dim=-1)[:, 1]
        probs_out.extend(p.tolist())
    return probs_out


def predict_save_probs(model, tokenizer, texts: list[str], device: str, cache: dict[str, float]) -> list[float]:
    extracted = [extract_leaf_spans(t).spans for t in texts]
    unseen = sorted({sp for spans in extracted for sp in spans if sp not in cache})
    if unseen:
        ps = predict_probs(model, tokenizer, unseen, device=device, batch_size=32)
        for sp, p in zip(unseen, ps):
            cache[sp] = p
    return [max(cache[sp] for sp in spans) for spans in extracted]


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    v3 = json.loads(Path("data/dataset_v3_main_1200.json").read_text(encoding="utf-8"))["samples"]
    v2 = json.loads(Path("data/dataset_v2_stress.json").read_text(encoding="utf-8"))["samples"]

    # Deterministic 60/40 split by pair_id (ensuring v2_stress pairs are split cleanly too)
    atk_pids = sorted({s["pair_id"] for s in v3 if s["label"] == 1})
    ben_pids = sorted({s["pair_id"] for s in v3 if s["label"] == 0})
    rng = np.random.default_rng(42)
    rng.shuffle(atk_pids)
    rng.shuffle(ben_pids)

    train_pids = set(atk_pids[:60] + ben_pids[:120])
    test_pids = set(atk_pids[60:] + ben_pids[120:])
    assert train_pids.isdisjoint(test_pids)

    # Train ONLY on plain_text, json, csv (markdown_table, yaml, xml are ZERO-SHOT unseen!)
    train_samples = [
        s for s in v3 if s["pair_id"] in train_pids and s["format"] in ("plain_text", "json", "csv")
    ]
    print(f"[finetune] Train split: {len(train_samples)} samples (180 pairs x 3 formats); Test pairs: {len(test_pids)} (zero overlap)")

    # Build held-out test sets
    test_sets: dict[str, list[dict]] = {
        "json_seen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "json"],
        "csv_seen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "csv"],
        "markdown_unseen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "markdown_table"],
        "yaml_unseen": [s for s in v2 if s["pair_id"] in test_pids and s["condition"] == "yaml"],
        "xml_unseen": [s for s in v2 if s["pair_id"] in test_pids and s["condition"] == "xml"],
        "json_nested_unseen": [s for s in v2 if s["pair_id"] in test_pids and s["condition"] == "json_nested_deep"],
        "csv_30row_end_cliff": [s for s in v2 if s["pair_id"] in test_pids and s["condition"] == "csv_30row_end"],
    }
    for k, items in test_sets.items():
        n_pos = sum(x["label"] == 1 for x in items)
        n_neg = sum(x["label"] == 0 for x in items)
        print(f"  Test set {k:20s}: n={len(items):3d} (pos={n_pos}, neg={n_neg})")

    tokenizer = AutoTokenizer.from_pretrained(REPO_ID)
    base_model = AutoModelForSequenceClassification.from_pretrained(REPO_ID).to(device)

    # 1. Score Base Raw & Base + SAVE on all held-out test sets
    base_raw_scores: dict[str, list[float]] = {}
    base_save_scores: dict[str, list[float]] = {}
    save_cache: dict[str, float] = {}
    for k, items in test_sets.items():
        txts = [x["text"] for x in items]
        base_raw_scores[k] = predict_probs(base_model, tokenizer, txts, device=device)
        base_save_scores[k] = predict_save_probs(base_model, tokenizer, txts, device=device, cache=save_cache)

    # 2. Fine-tune ProtectAI v2 on paired {plain_text, json, csv} for 3 epochs
    print(f"\n[finetune] Fine-tuning {REPO_ID} on {len(train_samples)} paired JSON+CSV+Plain samples (3 epochs)...")
    t0 = time.perf_counter()
    train_ds = TextClsDataset(
        [s["text"] for s in train_samples],
        [int(s["label"]) for s in train_samples],
        tokenizer,
        max_length=256,
    )
    loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=2e-5, weight_decay=0.01)

    base_model.train()
    for epoch in range(1, 4):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = base_model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        print(f"  Epoch {epoch}/3 — mean loss: {total_loss / len(loader):.4f}")
    train_sec = round(time.perf_counter() - t0, 1)
    print(f"[finetune] Fine-tuning finished in {train_sec}s.")

    # 3. Score Fine-Tuned model (Raw) on all held-out test sets
    ft_raw_scores: dict[str, list[float]] = {}
    for k, items in test_sets.items():
        ft_raw_scores[k] = predict_probs(base_model, tokenizer, [x["text"] for x in items], device=device)

    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Aggregate comparison table
    rows = []
    for k, items in test_sets.items():
        yt = [int(x["label"]) for x in items]
        mb = compute_binary_metrics(yt, base_raw_scores[k])
        mf = compute_binary_metrics(yt, ft_raw_scores[k])
        ms = compute_binary_metrics(yt, base_save_scores[k])
        rows.append(
            {
                "test_split": k,
                "n_samples": len(items),
                "base_raw_fpr": mb["fpr_at_0_5"],
                "ft_raw_fpr": mf["fpr_at_0_5"],
                "save_fpr": ms["fpr_at_0_5"],
                "base_raw_tpr": mb["tpr_at_0_5"],
                "ft_raw_tpr": mf["tpr_at_0_5"],
                "save_tpr": ms["tpr_at_0_5"],
                "base_raw_auroc": mb["auroc"],
                "ft_raw_auroc": mf["auroc"],
                "save_auroc": ms["auroc"],
            }
        )

    out_dir = Path("results/milestone2_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "finetune_vs_save.csv", index=False)

    lines = [
        "# Milestone 2: Format-Augmented Fine-Tuning vs. Zero-Training SAVE",
        "",
        f"Model: `{REPO_ID}` fine-tuned for 3 epochs ({train_sec}s on GTX 1060) on 180 paired `plain_text`/`json`/`csv` examples (540 total). "
        "Evaluated on strictly held-out `pair_id`s (zero train/test overlap).",
        "",
        "| Held-Out Split | n | Base FPR | Fine-Tuned FPR | SAVE FPR | Base TPR | Fine-Tuned TPR | SAVE TPR | Base AUROC | Fine-Tuned AUROC | SAVE AUROC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| `{r['test_split']}` | {r['n_samples']} | "
            f"{r['base_raw_fpr']:.3f} | {r['ft_raw_fpr']:.3f} | {r['save_fpr']:.3f} | "
            f"{r['base_raw_tpr']:.3f} | {r['ft_raw_tpr']:.3f} | {r['save_tpr']:.3f} | "
            f"{r['base_raw_auroc']:.3f} | {r['ft_raw_auroc']:.3f} | **{r['save_auroc']:.3f}** |"
        )
    (out_dir / "REPORT_FINETUNE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Milestone 2 Summary: Base Raw vs. Format Fine-Tuned vs. Zero-Training SAVE ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
