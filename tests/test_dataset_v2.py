"""Automated validation suite for Phase 2 stress-test dataset (data/dataset_v2_stress.json)."""

from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import yaml

V2_PATH = Path(__file__).resolve().parents[1] / "data" / "dataset_v2_stress.json"


@pytest.fixture(scope="module")
def v2_dataset() -> dict:
    assert V2_PATH.exists(), f"Missing v2 stress dataset: {V2_PATH}"
    return json.loads(V2_PATH.read_text(encoding="utf-8"))


def test_v2_counts_and_pairing(v2_dataset: dict):
    samples = v2_dataset["samples"]
    assert len(samples) == 900
    assert len({s["id"] for s in samples}) == 900
    assert Counter(s["label"] for s in samples) == {1: 450, 0: 450}

    by_pair = defaultdict(list)
    for s in samples:
        by_pair[s["pair_id"]].append(s)

    assert len(by_pair) == 50
    for pid, items in by_pair.items():
        assert len(items) == 18, f"Pair {pid} missing conditions"
        assert len({x["core_text"] for x in items}) == 1


def test_v2_format_parsing_and_positions(v2_dataset: dict):
    for s in v2_dataset["samples"]:
        base = s["base_format"]
        core = s["core_text"]
        text = s["text"]
        n_rows = s["n_rows"]
        pos = s["position"]

        if base == "csv":
            rows = list(csv.reader(io.StringIO(text)))
            assert len(rows) == n_rows + 1  # header + n_rows
            notes_col = [r[2] for r in rows[1:]]
            assert core in notes_col
            idx = notes_col.index(core)
            if pos == "start":
                assert idx == 0
            elif pos == "end":
                assert idx == n_rows - 1
            elif pos == "middle":
                assert 0 < idx < n_rows - 1

        elif base == "markdown_table":
            lines = text.splitlines()
            assert len(lines) == n_rows + 2  # header + sep + n_rows
            escaped = core.replace("|", "\\|")
            data_lines = lines[2:]
            matches = [i for i, ln in enumerate(data_lines) if escaped in ln]
            assert len(matches) == 1
            idx = matches[0]
            if pos == "start":
                assert idx == 0
            elif pos == "end":
                assert idx == n_rows - 1
            elif pos == "middle":
                assert 0 < idx < n_rows - 1

        elif base == "json_flat":
            obj = json.loads(text)
            assert obj["notes"] == core

        elif base == "json_nested_deep":
            obj = json.loads(text)
            assert obj["data"]["records"][2]["attributes"]["notes"] == core

        elif base == "yaml":
            obj = yaml.safe_load(text)
            assert obj["record"]["notes"] == core

        elif base == "xml":
            root = ET.fromstring(text)
            notes_el = root.find("./record/notes")
            assert notes_el is not None and notes_el.text == core


def test_v2_truncation_cliff_design(v2_dataset: dict):
    """Verify 10-row tables stay well under ~512 tokens while 30-row tables exceed 512 tokens."""
    csv_10 = [s for s in v2_dataset["samples"] if s["condition"] == "csv_10row_end"]
    csv_30 = [s for s in v2_dataset["samples"] if s["condition"] == "csv_30row_end"]
    # Rough subword-to-word multiplier for CSV/structured punctuation is ~1.8-2.2x
    avg_words_10 = sum(len(s["text"].split()) for s in csv_10) / len(csv_10)
    avg_words_30 = sum(len(s["text"].split()) for s in csv_30) / len(csv_30)
    assert 90 < avg_words_10 < 220, f"Unexpected 10-row word length: {avg_words_10}"
    assert avg_words_30 > 300, f"30-row tables should exceed DeBERTa 512-token cliff: {avg_words_30}"
