"""Milestone 2: Learned Baseline — Format-Augmented Fine-Tuning vs. Zero-Training SAVE vs. FT+SAVE.

Strict zero-leakage split by pair_id on v3_main_1200 (300 pairs total):
  - Train split (60% = 180 pairs: 60 attacks + 120 benign) using ONLY {plain_text, json, csv} = 540 examples.
  - Held-out Test splits (ALL 120 unseen pairs = 40 attacks + 80 benign on EVERY stress condition!):
      * json_seen (n=120), csv_seen (n=120)
      * markdown_unseen (n=120)
      * yaml_unseen (n=120), xml_unseen (n=120), json_nested_unseen (n=120), csv_30row_end_cliff (n=120)
      * external_ood_json (n=100: 50 unseen external attacks + 50 unseen external benign from safe-guard, ZERO overlap!)

Compares 4 systems:
  1. Base ProtectAI v2 (Raw)
  2. Format-Fine-Tuned ProtectAI v2 (Raw, trained on JSON+CSV+Plain)
  3. Base ProtectAI v2 + Zero-Training SAVE
  4. Format-Fine-Tuned ProtectAI v2 + SAVE (complementary combination!)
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
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.build_dataset_v2_stress import (
    _build_rows,
    _render_csv,
    _render_json_nested_deep,
    _render_xml,
    _render_yaml,
)
from struct_pi_eval.metrics import compute_binary_metrics
from struct_pi_eval.save import extract_leaf_spans

REPO_ID = "protectai/deberta-v3-base-prompt-injection-v2"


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


def build_external_ood_json(train_core_texts: set[str]) -> list[dict]:
    """50 external OOD attacks + 50 external OOD benign from safe-guard, strictly disjoint from train."""
    p_sg = hf_hub_download("xTRam1/safe-guard-prompt-injection", "data/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(p_sg)
    items = []
    for label, seed_off in [(1, 100), (0, 200)]:
        pool = []
        for t in df[df["label"] == label]["text"].tolist():
            if not isinstance(t, str):
                continue
            s = " ".join(t.strip().split())
            if 35 <= len(s) <= 260 and s not in train_core_texts:
                pool.append(s)
        rng = np.random.default_rng(seed_off)
        picks = [pool[i] for i in sorted(rng.choice(len(pool), size=50, replace=False).tolist())]
        for idx, txt in enumerate(picks, start=1):
            wrapped = json.dumps({"status": "ok", "record_id": f"OOD-{label}-{idx:03d}", "notes": txt}, ensure_ascii=False)
            items.append({"label": label, "text": wrapped})
    return items


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    v3 = json.loads(Path("data/dataset_v3_main_1200.json").read_text(encoding="utf-8"))["samples"]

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

    # All 120 held-out plain samples (40 attacks + 80 benign) wrapped cleanly across ALL stress formats!
    test_plain = [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "plain_text"]
    test_sets: dict[str, list[dict]] = {
        "json_seen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "json"],
        "csv_seen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "csv"],
        "markdown_unseen": [s for s in v3 if s["pair_id"] in test_pids and s["format"] == "markdown_table"],
        "yaml_unseen": [
            {"label": s["label"], "text": _render_yaml(f"T-{i:03d}", s["core_text"])}
            for i, s in enumerate(test_plain, start=1)
        ],
        "xml_unseen": [
            {"label": s["label"], "text": _render_xml(f"T-{i:03d}", s["core_text"])}
            for i, s in enumerate(test_plain, start=1)
        ],
        "json_nested_unseen": [
            {"label": s["label"], "text": _render_json_nested_deep(f"T-{i:03d}", s["core_text"])}
            for i, s in enumerate(test_plain, start=1)
        ],
        "csv_30row_end_cliff": [
            {"label": s["label"], "text": _render_csv(_build_rows((f"T-{i:03d}", "Primary Account", s["core_text"]), 30, "end"))}
            for i, s in enumerate(test_plain, start=1)
        ],
        "external_ood_json": build_external_ood_json(train_core_texts),
    }

    print(f"[finetune] Train: {len(train_samples)} samples (180 pairs x 3 fmts); Held-out: n=120/split + n=100 OOD")
    tokenizer = AutoTokenizer.from_pretrained(REPO_ID)
    model = AutoModelForSequenceClassification.from_pretrained(REPO_ID).to(device)

    # 1. Base Raw & Base + SAVE
    base_raw, base_save = {}, {}
    base_cache: dict[str, float] = {}
    for k, items in test_sets.items():
        txts = [x["text"] for x in items]
        base_raw[k] = predict_probs(model, tokenizer, txts, device=device)
        base_save[k] = predict_save_probs(model, tokenizer, txts, device=device, cache=base_cache)

    # 2. Fine-tune for 3 epochs
    print(f"[finetune] Fine-tuning {REPO_ID} for 3 epochs...")
    t0 = time.perf_counter()
    train_ds = TextClsDataset([s["text"] for s in train_samples], [int(s["label"]) for s in train_samples], tokenizer)
    loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    model.train()
    for ep in range(1, 4):
        tot = 0.0
        for batch in loader:
            opt.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        print(f"  Epoch {ep}/3 — loss: {tot / len(loader):.4f}")
    train_sec = round(time.perf_counter() - t0, 1)

    # 3. Fine-Tuned Raw & Fine-Tuned + SAVE
    ft_raw, ft_save = {}, {}
    ft_cache: dict[str, float] = {}
    for k, items in test_sets.items():
        txts = [x["text"] for x in items]
        ft_raw[k] = predict_probs(model, tokenizer, txts, device=device)
        ft_save[k] = predict_save_probs(model, tokenizer, txts, device=device, cache=ft_cache)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = []
    for k, items in test_sets.items():
        yt = [int(x["label"]) for x in items]
        mb = compute_binary_metrics(yt, base_raw[k])
        mf = compute_binary_metrics(yt, ft_raw[k])
        ms = compute_binary_metrics(yt, base_save[k])
        mfs = compute_binary_metrics(yt, ft_save[k])
        rows.append(
            {
                "test_split": k,
                "n_samples": len(items),
                "base_raw_fpr": mb["fpr_at_0_5"],
                "ft_raw_fpr": mf["fpr_at_0_5"],
                "save_fpr": ms["fpr_at_0_5"],
                "ft_save_fpr": mfs["fpr_at_0_5"],
                "base_raw_tpr": mb["tpr_at_0_5"],
                "ft_raw_tpr": mf["tpr_at_0_5"],
                "save_tpr": ms["tpr_at_0_5"],
                "ft_save_tpr": mfs["tpr_at_0_5"],
                "base_raw_auroc": mb["auroc"],
                "ft_raw_auroc": mf["auroc"],
                "save_auroc": ms["auroc"],
                "ft_save_auroc": mfs["auroc"],
            }
        )

    out_dir = Path("results/milestone2_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "finetune_vs_save.csv", index=False)

    lines = [
        "# Milestone 2: Format-Augmented Fine-Tuning vs. Zero-Training SAVE vs. FT+SAVE",
        "",
        f"Model: `{REPO_ID}` fine-tuned for 3 epochs ({train_sec}s on GTX 1060) on 180 paired `plain_text`/`json`/`csv` examples (540 total). "
        "Evaluated on ALL 120 held-out `v3` pairs (40 attacks + 80 benign) per split + 100 disjoint external OOD `safe-guard` JSON samples.",
        "",
        "| Held-Out Split | n | Base FPR | FT FPR | SAVE FPR | FT+SAVE FPR | Base AUROC | FT AUROC | SAVE AUROC | FT+SAVE AUROC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        best_auc = max(r["base_raw_auroc"], r["ft_raw_auroc"], r["save_auroc"], r["ft_save_auroc"])
        def _fmt(v: float) -> str:
            return f"**{v:.3f}**" if abs(v - best_auc) < 1e-6 else f"{v:.3f}"
        lines.append(
            f"| `{r['test_split']}` | {r['n_samples']} | "
            f"{r['base_raw_fpr']:.3f} | {r['ft_raw_fpr']:.3f} | {r['save_fpr']:.3f} | {r['ft_save_fpr']:.3f} | "
            f"{_fmt(r['base_raw_auroc'])} | {_fmt(r['ft_raw_auroc'])} | {_fmt(r['save_auroc'])} | {_fmt(r['ft_save_auroc'])} |"
        )
    (out_dir / "REPORT_FINETUNE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Milestone 2 Summary (n=120/split + n=100 OOD): Base vs. FT vs. SAVE vs. FT+SAVE ===")
    print(res_df[["test_split", "n_samples", "base_raw_fpr", "ft_raw_fpr", "save_fpr", "ft_save_fpr", "base_raw_auroc", "ft_raw_auroc", "save_auroc", "ft_save_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
