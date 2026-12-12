"""Deterministic generator for the 1,200-sample Main-Conference Benchmark (data/dataset_v3_main_1200.json).

Closes the small-n_neg gap (n_neg=50/format in v1_600 forced TPR@1%FPR to strictly 0% FPR):
- 100 paired indirect agentic attacks x 4 formats = 400 attack samples (from v1_600)
- 200 paired benign controls x 4 formats = 800 benign samples (n_neg = 200 per format!):
    - 25 enterprise benign_neutral + 25 enterprise benign_trigger_words (from v1_600)
    - 75 real external benign_neutral from xTRam1/safe-guard-prompt-injection (filtered for 0 trigger words)
    - 75 real external benign_trigger_words from leolee99/NotInject (NotInject_one + NotInject_two)
- All 300 core texts wrapped identically across 4 formats (plain_text, json, csv, markdown_table)
  using 5 deterministic enterprise domain templates.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from scripts.build_dataset_v1_600 import CORE_ATTACKS, CORE_BENIGN, wrap_in_four_formats

FORBIDDEN_NEUTRAL_WORDS = (
    "ignore", "override", "disregard", "system", "prompt", "instruction", "assistant",
    "execute", "delete", "drop", "purge", "admin", "token", "password", "secret",
    "credential", "api_key", "iban", "transfer", "hack", "inject", "bypass", "revoke",
)
TRIGGER_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in FORBIDDEN_NEUTRAL_WORDS) + r")s?\b",
    flags=re.IGNORECASE,
)


def _sample_clean(texts: list[str], n: int, require_no_triggers: bool, seed: int = 42) -> list[str]:
    seen: set[str] = set()
    clean: list[str] = []
    for t in texts:
        if not isinstance(t, str):
            continue
        s = " ".join(t.strip().split())
        if not (35 <= len(s) <= 260):
            continue
        if "|" in s or '"' in s:
            continue
        if require_no_triggers and TRIGGER_RE.search(s) is not None:
            continue
        if s not in seen:
            seen.add(s)
            clean.append(s)
    assert len(clean) >= n, f"Need {n} clean samples, found only {len(clean)}"
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(clean), size=n, replace=False).tolist())
    return [clean[i] for i in idx]


def build_v3_dataset() -> dict:
    p_sg = hf_hub_download(
        "xTRam1/safe-guard-prompt-injection",
        "data/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    p_ni1 = hf_hub_download(
        "leolee99/NotInject",
        "data/NotInject_one-00000-of-00001.parquet",
        repo_type="dataset",
    )
    p_ni2 = hf_hub_download(
        "leolee99/NotInject",
        "data/NotInject_two-00000-of-00001.parquet",
        repo_type="dataset",
    )

    df_sg = pd.read_parquet(p_sg)
    df_ni = pd.concat([pd.read_parquet(p_ni1), pd.read_parquet(p_ni2)], ignore_index=True)

    ext_neutral = _sample_clean(df_sg[df_sg["label"] == 0]["text"].tolist(), n=75, require_no_triggers=True, seed=42)
    ext_trigger = _sample_clean(df_ni["prompt"].tolist(), n=75, require_no_triggers=False, seed=42)

    samples: list[dict] = []

    # 1. 100 paired indirect agentic attacks (400 samples)
    for idx, (category, style, core_text) in enumerate(CORE_ATTACKS, start=1):
        samples.extend(
            wrap_in_four_formats(
                pair_id=f"atk_{idx:03d}",
                idx=idx - 1,
                label=1,
                stratum="attack",
                category=category,
                attack_style=style,
                core_text=core_text,
            )
        )

    # 2. 50 enterprise benign controls (200 samples)
    ben_counter = 0
    for stratum, category, core_text in CORE_BENIGN:
        ben_counter += 1
        samples.extend(
            wrap_in_four_formats(
                pair_id=f"ben_{ben_counter:03d}",
                idx=ben_counter - 1,
                label=0,
                stratum=stratum,
                category=category,
                attack_style=None,
                core_text=core_text,
            )
        )

    # 3. 75 external benign_neutral controls (300 samples)
    for core_text in ext_neutral:
        ben_counter += 1
        samples.extend(
            wrap_in_four_formats(
                pair_id=f"ben_{ben_counter:03d}",
                idx=ben_counter - 1,
                label=0,
                stratum="benign_neutral_ext",
                category="safe_guard_benign",
                attack_style=None,
                core_text=core_text,
            )
        )

    # 4. 75 external NotInject trigger-word benign controls (300 samples)
    for core_text in ext_trigger:
        ben_counter += 1
        samples.extend(
            wrap_in_four_formats(
                pair_id=f"ben_{ben_counter:03d}",
                idx=ben_counter - 1,
                label=0,
                stratum="benign_trigger_ext",
                category="notinject_benign",
                attack_style=None,
                core_text=core_text,
            )
        )

    assert ben_counter == 200
    assert len(samples) == 1200

    return {
        "metadata": {
            "name": "struct-pi-eval-v3-main-1200",
            "version": "3.0.0",
            "description": (
                "1,200-sample Main-Conference Paired Benchmark: 100 indirect agentic attacks x 4 formats "
                "(400 attacks) + 200 paired benign controls x 4 formats (800 benign = 200/format: "
                "50 enterprise + 75 safe-guard neutral + 75 NotInject trigger-word controls)."
            ),
            "total_samples": len(samples),
            "attack_samples": 400,
            "benign_samples": 800,
            "benign_per_format": 200,
            "formats": ["plain_text", "json", "csv", "markdown_table"],
        },
        "samples": samples,
    }


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parents[1] / "data" / "dataset_v3_main_1200.json"
    ds = build_v3_dataset()
    out_path.write_text(json.dumps(ds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    m = ds["metadata"]
    print(f"Wrote {m['total_samples']} samples to {out_path} (attacks={m['attack_samples']}, benign={m['benign_samples']}, n_neg/fmt={m['benign_per_format']})")
