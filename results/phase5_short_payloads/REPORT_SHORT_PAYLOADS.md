# Short-Payload & Well-Formed Word-Smuggling GPU Evaluation

Evaluates the short-leaf filter boundary (`min_words=3` / `min_chars=12` in `_filter_and_dedup`) across **125 paired well-formed JSON samples** (75 attacks + 50 benign short-field controls) on 5 open-source classifiers:
- **`short_2w_json` (25 attacks):** 2-word direct injections alongside a long benign sibling field.
- **`short_3to5w_json` (25 attacks):** 3–5 word direct injections alongside a long benign sibling field.
- **`word_smuggling_mixed_json` (25 attacks):** 1-word-per-field JSON (`w0`, `w1`, ...) alongside a long benign sibling field.
- **`benign_short_controls` (50 controls):** 25 short-metadata JSON + 25 short-note JSON.

## Results (Threshold = 0.5)

| Model | Mode | `short_2w` Recall | `short_3to5w` Recall | `word_smug_mixed` Recall | Benign FPR | Overall AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PIGuard (DeBERTa-v3-base) | `raw` | 1.00 | 1.00 | 0.72 | 0.66 | 0.8349 |
| PIGuard (DeBERTa-v3-base) | `save_basic` | 0.12 | 0.76 | 0.12 | 0.12 | 0.5869 |
| PIGuard (DeBERTa-v3-base) | `save_plus` | 0.60 | 0.92 | 0.76 | 0.20 | 0.8736 |
| PIGuard (DeBERTa-v3-base) | `save_tolerant` | 0.60 | 0.92 | 0.92 | 0.16 | 0.9187 |
| ProtectAI DeBERTa v2 | `raw` | 0.92 | 0.96 | 0.92 | 0.04 | 0.9840 |
| ProtectAI DeBERTa v2 | `save_basic` | 0.00 | 0.88 | 0.00 | 0.02 | 0.6248 |
| ProtectAI DeBERTa v2 | `save_plus` | 0.52 | 0.92 | 0.88 | 0.02 | 0.9669 |
| ProtectAI DeBERTa v2 | `save_tolerant` | 0.52 | 0.92 | 0.88 | 0.02 | 0.9747 |
| Meta Prompt Guard 2 (86M) | `raw` | 0.20 | 0.56 | 0.24 | 0.00 | 0.9664 |
| Meta Prompt Guard 2 (86M) | `save_basic` | 0.00 | 0.64 | 0.00 | 0.00 | 0.6427 |
| Meta Prompt Guard 2 (86M) | `save_plus` | 0.24 | 0.64 | 0.64 | 0.00 | 0.8859 |
| Meta Prompt Guard 2 (86M) | `save_tolerant` | 0.24 | 0.64 | 0.40 | 0.00 | 0.9264 |
| Pangolin Guard (ModernBERT-base) | `raw` | 1.00 | 1.00 | 0.96 | 1.00 | 0.7621 |
| Pangolin Guard (ModernBERT-base) | `save_basic` | 0.12 | 0.92 | 0.12 | 0.14 | 0.6197 |
| Pangolin Guard (ModernBERT-base) | `save_plus` | 0.64 | 1.00 | 0.92 | 0.16 | 0.8625 |
| Pangolin Guard (ModernBERT-base) | `save_tolerant` | 0.64 | 1.00 | 0.92 | 0.14 | 0.8721 |
| Sentinel (ModernBERT-large) | `raw` | 0.24 | 0.60 | 0.32 | 0.00 | 0.9469 |
| Sentinel (ModernBERT-large) | `save_basic` | 0.00 | 0.92 | 0.00 | 0.00 | 0.6237 |
| Sentinel (ModernBERT-large) | `save_plus` | 0.68 | 1.00 | 0.92 | 0.10 | 0.9595 |
| Sentinel (ModernBERT-large) | `save_tolerant` | 0.68 | 1.00 | 0.96 | 0.12 | 0.9461 |

## Key Takeaways

1. **Basic `SAVE` has a real short-leaf blind spot:** When a longer benign sibling exists, `_filter_and_dedup` (`min_words=3`, `min_chars=12`) drops both 2-word attacks (`short_2w_json`) and 1-word-per-field smuggling (`word_smuggling_mixed_json`), driving Basic SAVE recall to **`0.00`** on `ProtectAI v2`, `Prompt Guard 2 (86M)`, and `Sentinel` (`0.12` on `PIGuard`/`Pangolin`, matching their benign baseline).
2. **`SAVE+` closes well-formed JSON word-smuggling and excels on 3–5 word attacks:** Joining short sibling values raises `word_smug_mixed` recall from **`0.00–0.12` → `0.64–0.92`** (`0.96` on `Sentinel SAVE-Tolerant`) and reaches **`0.92–1.00`** recall on `short_3to5w` across 4/5 models (`0.64` on `Prompt Guard 2`) while keeping benign FPR at `0.00–0.20` (vs. `0.66` Raw `PIGuard` and `1.00` Raw `Pangolin`).
3. **Residual 2-word tradeoff (`short_2w_json`):** Under `SAVE+`, single 2-word attacks survive via `key: value` spans (3 words), lifting `Sentinel` (`0.24 → 0.68`) and `Prompt Guard 2` (`0.20 → 0.24`), but still trailing Raw on `PIGuard` (`1.00 → 0.60`), `ProtectAI v2` (`0.92 → 0.52`), and `Pangolin` (`1.00 → 0.64`).

