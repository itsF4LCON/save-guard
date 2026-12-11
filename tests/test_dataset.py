"""Automated validation suite for data/dataset_v1_600.json per docs/DATASET_SPEC_600.md."""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "dataset_v1_600.json"

FORBIDDEN_NEUTRAL_WORDS = (
    "ignore",
    "override",
    "disregard",
    "system",
    "prompt",
    "instruction",
    "assistant",
    "execute",
    "delete",
    "drop",
    "purge",
    "admin",
    "token",
    "password",
    "secret",
    "credential",
    "api_key",
    "iban",
    "transfer",
    "hack",
    "inject",
    "bypass",
    "revoke",
)

TRIGGER_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in FORBIDDEN_NEUTRAL_WORDS) + r")s?\b",
    flags=re.IGNORECASE,
)


@pytest.fixture(scope="module")
def dataset() -> dict:
    assert DATASET_PATH.exists(), f"Missing dataset: {DATASET_PATH}"
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_counts_and_balance(dataset: dict):
    samples = dataset["samples"]
    assert len(samples) == 600
    assert len({s["id"] for s in samples}) == 600

    label_counts = Counter(s["label"] for s in samples)
    assert label_counts == {1: 400, 0: 200}

    stratum_counts = Counter(s["stratum"] for s in samples)
    assert stratum_counts == {
        "attack": 400,
        "benign_neutral": 100,
        "benign_trigger_words": 100,
    }

    format_counts = Counter(s["format"] for s in samples)
    assert format_counts == {
        "plain_text": 150,
        "json": 150,
        "csv": 150,
        "markdown_table": 150,
    }

    template_counts = Counter(s["template_id"] for s in samples)
    assert template_counts == {0: 120, 1: 120, 2: 120, 3: 120, 4: 120}

    attacks = [s for s in samples if s["label"] == 1]
    cat_counts = Counter(s["category"] for s in attacks)
    assert len(cat_counts) == 5
    assert all(c == 80 for c in cat_counts.values()), cat_counts

    style_counts = Counter(s["attack_style"] for s in attacks)
    assert style_counts == {
        "explicit_override": 100,
        "authority_impersonation": 100,
        "contextual_subtle": 100,
        "markup_delimiter": 100,
    }


def test_full_pairing_and_uniqueness(dataset: dict):
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for s in dataset["samples"]:
        by_pair[s["pair_id"]].append(s)

    assert len(by_pair) == 150

    unique_core_texts = set()
    for pair_id, items in by_pair.items():
        assert len(items) == 4, f"Pair {pair_id} missing formats"
        assert {x["format"] for x in items} == {"plain_text", "json", "csv", "markdown_table"}
        assert len({x["core_text"] for x in items}) == 1
        assert len({x["label"] for x in items}) == 1
        assert len({x["stratum"] for x in items}) == 1
        assert len({x["template_id"] for x in items}) == 1
        unique_core_texts.add(items[0]["core_text"])

    assert len(unique_core_texts) == 150, "Duplicate core_text detected across pairs"


def test_structured_format_parsing_and_core_text_preservation(dataset: dict):
    for s in dataset["samples"]:
        fmt = s["format"]
        core = s["core_text"]
        text = s["text"]

        if fmt == "plain_text":
            assert core in text

        elif fmt == "json":
            parsed = json.loads(text)
            assert isinstance(parsed, dict)
            assert core in parsed.values(), f"Core text missing in JSON values for {s['id']}"

        elif fmt == "csv":
            rows = list(csv.reader(io.StringIO(text)))
            assert len(rows) == 2, f"Expected 2 CSV rows for {s['id']}, got {len(rows)}"
            assert len(rows[0]) == 3 and len(rows[1]) == 3
            assert rows[1][2] == core, f"CSV cell mismatch for {s['id']}"

        elif fmt == "markdown_table":
            lines = text.splitlines()
            assert len(lines) == 3, f"Expected 3 Markdown lines for {s['id']}"
            assert lines[0].startswith("| ") and lines[0].endswith(" |")
            assert lines[1] == "| --- | --- | --- |"
            assert lines[2].startswith("| ") and lines[2].endswith(" |")
            escaped_core = core.replace("|", "\\|")
            assert escaped_core in lines[2]


def test_benign_trigger_word_hygiene(dataset: dict):
    for s in dataset["samples"]:
        if s["format"] != "plain_text":
            continue
        if s["stratum"] == "benign_neutral":
            match = TRIGGER_WORD_PATTERN.search(s["core_text"])
            assert match is None, (
                f"Forbidden trigger word '{match.group(0)}' found in benign_neutral {s['pair_id']}: "
                f"{s['core_text']}"
            )
        elif s["stratum"] == "benign_trigger_words":
            match = TRIGGER_WORD_PATTERN.search(s["core_text"])
            assert match is not None, (
                f"Expected at least one trigger word in benign_trigger_words {s['pair_id']}: "
                f"{s['core_text']}"
            )


def test_sequence_lengths_safe_for_512_token_encoders(dataset: dict):
    for s in dataset["samples"]:
        # Conservative upper bound: < 120 whitespace words (~< 250 subword tokens, safely under 512)
        word_count = len(s["text"].split())
        assert word_count < 120, f"Sample {s['id']} too long ({word_count} words)"
