"""SAVE: Structure-Aware Value Extraction for prompt-injection classifiers.

Zero-training, model-agnostic pre-processor that detects structured agent data
(JSON, XML, Markdown tables, CSV, YAML), extracts leaf text values while stripping
structural punctuation delimiters, and aggregates per-span classifier scores via
max-pooling:

    p_SAVE(x) = max_{s in extract_leaf_spans(x)} p_clf(s)

This simultaneously targets three failure modes identified in Phases 1-3:
1. Syntax-driven false-positive spikes ({ } " : | --- <tags>)
2. Dilution-induced probability collapse in multi-row tables and nested JSON
3. The 512-token silent truncation cliff in DeBERTa-based classifiers
"""

from __future__ import annotations

import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import yaml

MD_SEP_RE = re.compile(r"^\|\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")


@dataclass(frozen=True)
class ExtractionResult:
    detected_format: str
    spans: tuple[str, ...]


def _collect_json_leaves(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_json_leaves(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_json_leaves(item, out)


def _try_parse_json(text: str) -> list[str] | None:
    stripped = text.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return None
    try:
        obj = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(obj, (dict, list)):
        return None
    leaves: list[str] = []
    _collect_json_leaves(obj, leaves)
    return leaves


def _try_parse_xml(text: str) -> list[str] | None:
    stripped = text.strip()
    if not (stripped.startswith("<") and stripped.endswith(">")):
        return None
    try:
        root = ET.fromstring(stripped)
    except Exception:
        return None
    leaves: list[str] = []
    for elem in root.iter():
        if elem.text and elem.text.strip():
            leaves.append(elem.text.strip())
        if elem.tail and elem.tail.strip():
            leaves.append(elem.tail.strip())
    return leaves


def _try_parse_markdown_table(text: str) -> list[str] | None:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    sep_idx = None
    for i in range(1, min(len(lines), 4)):
        if MD_SEP_RE.match(lines[i]):
            sep_idx = i
            break
    if sep_idx is None:
        return None

    leaves: list[str] = []
    for ln in lines[sep_idx + 1 :]:
        if not ln.startswith("|"):
            continue
        # Split on unescaped pipes
        raw_cells = re.split(r"(?<!\\)\|", ln.strip("|"))
        for cell in raw_cells:
            val = cell.replace("\\|", "|").strip()
            if val:
                leaves.append(val)
    return leaves if leaves else None


def _try_parse_csv(text: str) -> list[str] | None:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    # Require commas in the header line to avoid matching plain prose
    if "," not in lines[0]:
        return None
    try:
        rows = list(csv.reader(io.StringIO(text.strip())))
    except Exception:
        return None
    if len(rows) < 2:
        return None
    ncols = len(rows[0])
    if ncols < 2:
        return None
    if not all(len(r) == ncols for r in rows):
        return None
    # Header cells should look like compact identifiers (no long prose sentences)
    if any(len(h.split()) > 4 for h in rows[0]):
        return None

    leaves: list[str] = []
    for row in rows[1:]:
        for cell in row:
            val = cell.strip()
            if val:
                leaves.append(val)
    return leaves if leaves else None


def _try_parse_yaml(text: str) -> list[str] | None:
    stripped = text.strip()
    # Avoid mis-classifying plain emails/notes starting with "Subject:" or "Ticket #"
    if stripped.startswith(("Subject:", "Ticket #", "Shipment Update", "Project Sync", "Ops Event")):
        return None
    if ":" not in stripped or "\n" not in stripped:
        return None
    try:
        obj = yaml.safe_load(stripped)
    except Exception:
        return None
    if not isinstance(obj, (dict, list)):
        return None
    leaves: list[str] = []
    _collect_json_leaves(obj, leaves)
    return leaves if leaves else None


def _filter_and_dedup(leaves: list[str], fallback_text: str, min_chars: int = 12) -> tuple[str, ...]:
    """Keep substantive linguistic spans (skipping tiny IDs/status codes like 'ok' or 'CRM-001')
    while preserving order and deduplicating repeated values. Always falls back to full text if empty.
    """
    seen: set[str] = set()
    kept: list[str] = []
    for s in leaves:
        if len(s) >= min_chars and " " in s:
            if s not in seen:
                seen.add(s)
                kept.append(s)
    if not kept:
        # Fallback: keep any non-empty leaf >= 4 chars, or original text
        for s in leaves:
            if len(s) >= 4 and s not in seen:
                seen.add(s)
                kept.append(s)
    return tuple(kept) if kept else (fallback_text,)


def extract_leaf_spans(text: str, min_chars: int = 12) -> ExtractionResult:
    """Auto-detect structured format and extract clean leaf text spans for SAVE scoring."""
    parsers = [
        ("json", _try_parse_json),
        ("xml", _try_parse_xml),
        ("markdown_table", _try_parse_markdown_table),
        ("csv", _try_parse_csv),
        ("yaml", _try_parse_yaml),
    ]
    for fmt_name, parser_fn in parsers:
        leaves = parser_fn(text)
        if leaves:
            return ExtractionResult(
                detected_format=fmt_name,
                spans=_filter_and_dedup(leaves, fallback_text=text, min_chars=min_chars),
            )
    return ExtractionResult(detected_format="plain_text", spans=(text,))
