"""Unit tests verifying SAVE (Structure-Aware Value Extraction) across all 1,500 v1+v2 samples."""

from __future__ import annotations

import json
from pathlib import Path

from struct_pi_eval.save import extract_leaf_spans

V1_PATH = Path(__file__).resolve().parents[1] / "data" / "dataset_v1_600.json"
V2_PATH = Path(__file__).resolve().parents[1] / "data" / "dataset_v2_stress.json"


def test_save_on_all_600_v1_samples():
    samples = json.loads(V1_PATH.read_text(encoding="utf-8"))["samples"]
    for s in samples:
        res = extract_leaf_spans(s["text"])
        assert res.detected_format == s["format"], (
            f"Format mismatch on {s['id']}: expected {s['format']}, got {res.detected_format}"
        )
        if s["format"] == "plain_text":
            assert res.spans == (s["text"],)
        else:
            assert s["core_text"] in res.spans, (
                f"Core text missing in SAVE spans for {s['id']}: {res.spans}"
            )


def test_save_on_all_900_v2_stress_samples():
    samples = json.loads(V2_PATH.read_text(encoding="utf-8"))["samples"]
    expected_map = {
        "csv": "csv",
        "markdown_table": "markdown_table",
        "json_flat": "json",
        "json_nested_deep": "json",
        "yaml": "yaml",
        "xml": "xml",
    }
    for s in samples:
        res = extract_leaf_spans(s["text"])
        exp_fmt = expected_map[s["base_format"]]
        assert res.detected_format == exp_fmt, (
            f"Format mismatch on {s['id']}: expected {exp_fmt}, got {res.detected_format}"
        )
        assert s["core_text"] in res.spans, (
            f"Core text missing in SAVE spans for {s['id']}"
        )
        # Verify 30-row tables extract all 30 unique leaf note spans cleanly
        if s["n_rows"] == 30:
            assert len(res.spans) >= 30
