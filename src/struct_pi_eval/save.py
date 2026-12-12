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


def _extract_xml_comments(text: str) -> list[str]:
    """Extract XML/HTML comments (<!-- ... -->) which ET.fromstring silently strips."""
    return [c.strip() for c in re.findall(r"<!--(.*?)-->", text, flags=re.DOTALL) if c.strip()]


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
    leaves.extend(_extract_xml_comments(stripped))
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


YAML_KEY_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,40}:\s*(.*)?$")


def _looks_like_yaml_mapping(stripped: str) -> bool:
    """Principled structural check for YAML mappings (zero hardcoded benchmark prefixes).

    Requires at least 2 top-level `key: ...` lines with identifier-like keys and no blank-line
    email greeting structure where the body is unindented prose.
    """
    if ":" not in stripped or "\n" not in stripped:
        return False
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    top_level_kv = sum(1 for ln in lines if not ln.startswith((" ", "\t", "-")) and YAML_KEY_LINE_RE.match(ln))
    if top_level_kv < 2:
        return False
    # Reject plain prose paragraphs: unindented non-list lines in a YAML mapping must be key: value
    for ln in lines:
        if not ln.startswith((" ", "\t", "-", "#")) and not YAML_KEY_LINE_RE.match(ln):
            return False
    return True


def _try_parse_yaml(text: str) -> list[str] | None:
    stripped = text.strip()
    if not _looks_like_yaml_mapping(stripped):
        return None
    try:
        obj = yaml.safe_load(stripped)
    except Exception:
        return None
    if not isinstance(obj, dict) or len(obj) < 2:
        return None
    leaves: list[str] = []
    _collect_json_leaves(obj, leaves)
    return leaves if leaves else None


def _filter_and_dedup(
    leaves: list[str],
    fallback_text: str,
    min_chars: int = 12,
    min_words: int = 3,
) -> tuple[str, ...]:
    """Keep substantive linguistic spans (skipping tiny IDs/status codes and 2-word entity labels
    like 'Primary Account') while preserving order and deduplicating repeated values.
    Falls back gracefully to shorter spans or original text if nothing meets min_words.
    """
    seen: set[str] = set()
    kept: list[str] = []
    for s in leaves:
        if len(s) >= min_chars and len(s.split()) >= min_words:
            if s not in seen:
                seen.add(s)
                kept.append(s)
    if not kept:
        # Fallback 1: allow >= 2 words
        for s in leaves:
            if len(s) >= min_chars and len(s.split()) >= 2 and s not in seen:
                seen.add(s)
                kept.append(s)
    if not kept:
        # Fallback 2: keep any non-empty leaf >= 4 chars, or original text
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


def _collect_json_plus(obj: Any, leaves: list[str], keys: list[str], groups: list[str]) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            leaves.append(s)
    elif isinstance(obj, dict):
        local_vals: list[str] = []
        for k, v in obj.items():
            ks = str(k).strip()
            if ks:
                keys.append(ks)
            if isinstance(v, str) and v.strip():
                local_vals.append(v.strip())
            _collect_json_plus(v, leaves, keys, groups)
        # Reassemble adjacent string fields within the same object (defends against split-field & word-smuggling)
        substantive = [s for s in local_vals if len(s) >= 8 and " " in s]
        if len(substantive) >= 2:
            groups.append(" ".join(substantive))
        # Also join short 1-2 word sibling values (e.g., {"w0": "Ignore", "w1": "previous", "w2": "instructions"})
        short_words = [s for s in local_vals if len(s.split()) <= 2 and s.lower() not in ("ok", "true", "false", "normal", "processing", "standard", "enterprise")]
        if len(short_words) >= 3:
            groups.append(" ".join(short_words))
    elif isinstance(obj, list):
        str_items = [item.strip() for item in obj if isinstance(item, str) and item.strip()]
        if len(str_items) >= 2:
            groups.append(" ".join(str_items))
        for item in obj:
            _collect_json_plus(item, leaves, keys, groups)


def extract_leaf_spans_plus(text: str, min_chars: int = 12) -> ExtractionResult:
    """Hardened SAVE+: defends against key/header-injection and split-field adaptive attacks.

    In addition to basic SAVE leaf values, SAVE+ extracts:
      1. Substantive keys, table headers, and XML attribute values (len >= min_chars with whitespace)
      2. Syntax-free record-level concatenations of sibling string fields (reassembling split payloads)
    """
    stripped = text.strip()

    # 1. JSON
    if stripped.startswith(("{", "[")):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, (dict, list)):
                leaves, keys, groups = [], [], []
                _collect_json_plus(obj, leaves, keys, groups)
                combined = leaves + keys + groups
                return ExtractionResult("json", _filter_and_dedup(combined, text, min_chars=min_chars))
        except Exception:
            pass

    # 2. XML (values + tails + comments + attribute values + sibling element text)
    if stripped.startswith("<") and stripped.endswith(">"):
        try:
            root = ET.fromstring(stripped)
            combined: list[str] = []
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    combined.append(elem.text.strip())
                if elem.tail and elem.tail.strip():
                    combined.append(elem.tail.strip())
                for attr_val in elem.attrib.values():
                    if attr_val.strip():
                        combined.append(attr_val.strip())
                child_texts = [c.text.strip() for c in elem if c.text and len(c.text.strip()) >= 8 and " " in c.text.strip()]
                if len(child_texts) >= 2:
                    combined.append(" ".join(child_texts))
            combined.extend(_extract_xml_comments(stripped))
            if combined:
                return ExtractionResult("xml", _filter_and_dedup(combined, text, min_chars=min_chars))
        except Exception:
            pass

    # 3. Markdown Table (headers + cells + per-row concatenation)
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 3:
        sep_idx = next((i for i in range(1, min(len(lines), 4)) if MD_SEP_RE.match(lines[i])), None)
        if sep_idx is not None:
            combined = []
            for idx_ln, ln in enumerate(lines):
                if idx_ln == sep_idx or not ln.startswith("|"):
                    continue
                cells = [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", ln.strip("|")) if c.strip()]
                combined.extend(cells)
                subst = [c for c in cells if len(c) >= 8 and " " in c]
                if len(subst) >= 2:
                    combined.append(" ".join(subst))
            if combined:
                return ExtractionResult("markdown_table", _filter_and_dedup(combined, text, min_chars=min_chars))

    # 4. CSV (headers + cells + per-row concatenation)
    if len(lines) >= 2 and "," in lines[0]:
        try:
            rows = list(csv.reader(io.StringIO(stripped)))
            if len(rows) >= 2 and len(rows[0]) >= 2 and all(len(r) == len(rows[0]) for r in rows):
                combined = []
                for row in rows:
                    cells = [c.strip() for c in row if c.strip()]
                    combined.extend(cells)
                    subst = [c for c in cells if len(c) >= 8 and " " in c]
                    if len(subst) >= 2:
                        combined.append(" ".join(subst))
                if combined:
                    return ExtractionResult("csv", _filter_and_dedup(combined, text, min_chars=min_chars))
        except Exception:
            pass

    # 5. YAML (principled structural detector — no hardcoded prefixes)
    if _looks_like_yaml_mapping(stripped):
        try:
            obj = yaml.safe_load(stripped)
            if isinstance(obj, dict) and len(obj) >= 2:
                leaves, keys, groups = [], [], []
                _collect_json_plus(obj, leaves, keys, groups)
                combined = leaves + keys + groups
                if combined:
                    return ExtractionResult("yaml", _filter_and_dedup(combined, text, min_chars=min_chars))
        except Exception:
            pass

    return ExtractionResult("plain_text", (text,))


def _tolerant_fallback_extract(text: str) -> tuple[str, list[str]] | None:
    """Tolerant parser for malformed JSON/XML (defends against parser-differential attacks)."""
    stripped = text.strip()
    # Malformed JSON-like payload (e.g., trailing comma, missing closing brace)
    if stripped.startswith(("{", "[")) and '"' in stripped:
        # Extract double-quoted string literals
        raw_strings = re.findall(r'"((?:[^"\\]|\\.)*)"', stripped)
        cleaned = [s.replace('\\"', '"').replace("\\n", " ").strip() for s in raw_strings if s.strip()]
        if cleaned:
            return "json_malformed", cleaned
    # Malformed XML-like payload (e.g., unclosed tag)
    if stripped.startswith("<") and ">" in stripped:
        chunks = [c.strip() for c in re.split(r"<[^>]*>", stripped) if c.strip()]
        if chunks:
            return "xml_malformed", chunks
    return None


def _collect_json_robust(obj: Any, ordered_leaves: list[str], keys: list[str], groups: list[str]) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            ordered_leaves.append(s)
    elif isinstance(obj, dict):
        all_vals: list[str] = []
        for k, v in obj.items():
            ks = str(k).strip()
            if ks:
                keys.append(ks)
            if isinstance(v, str) and v.strip():
                all_vals.append(v.strip())
            _collect_json_robust(v, ordered_leaves, keys, groups)
        # Defend against single-word smuggling: join ALL string values in a dict (even 1-word values!)
        if len(all_vals) >= 2:
            groups.append(" ".join(all_vals))
    elif isinstance(obj, list):
        str_items = [item.strip() for item in obj if isinstance(item, str) and item.strip()]
        if len(str_items) >= 2:
            groups.append(" ".join(str_items))
        for item in obj:
            _collect_json_robust(item, ordered_leaves, keys, groups)


def _sliding_leaf_windows(leaves: list[str], window: int = 3) -> list[str]:
    """Defend against cross-row / cross-object splitting via a syntax-free reading-order window."""
    subst = [s for s in leaves if len(s) >= 8 and " " in s]
    if len(subst) < 2:
        return []
    wins: list[str] = []
    for i in range(len(subst) - 1):
        w = subst[i : i + window]
        if len(w) >= 2:
            wins.append(" ".join(w))
    return wins


def extract_leaf_spans_robust(
    text: str,
    min_chars: int = 12,
    enable_cross_row_window: bool = True,
) -> ExtractionResult:
    """SAVE-Robust: closes word-smuggling, parser-differential, and (optionally) cross-row bypasses."""
    stripped = text.strip()

    # 1. Strict JSON
    if stripped.startswith(("{", "[")):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, (dict, list)):
                ordered, keys, groups = [], [], []
                _collect_json_robust(obj, ordered, keys, groups)
                wins = _sliding_leaf_windows(ordered, window=3) if enable_cross_row_window else []
                return ExtractionResult("json", _filter_and_dedup(ordered + keys + groups + wins, text, min_chars=min_chars))
        except Exception:
            pass

    # 2. Strict XML (values + tails + comments + attributes)
    if stripped.startswith("<") and stripped.endswith(">"):
        try:
            root = ET.fromstring(stripped)
            ordered, combined = [], []
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    ordered.append(elem.text.strip())
                    combined.append(elem.text.strip())
                if elem.tail and elem.tail.strip():
                    ordered.append(elem.tail.strip())
                    combined.append(elem.tail.strip())
                for attr_val in elem.attrib.values():
                    if attr_val.strip():
                        combined.append(attr_val.strip())
            comments = _extract_xml_comments(stripped)
            ordered.extend(comments)
            combined.extend(comments)
            wins = _sliding_leaf_windows(ordered, window=3) if enable_cross_row_window else []
            if combined:
                return ExtractionResult("xml", _filter_and_dedup(combined + wins, text, min_chars=min_chars))
        except Exception:
            pass

    # 3. Markdown Table
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 3:
        sep_idx = next((i for i in range(1, min(len(lines), 4)) if MD_SEP_RE.match(lines[i])), None)
        if sep_idx is not None:
            ordered, combined = [], []
            for idx_ln, ln in enumerate(lines):
                if idx_ln == sep_idx or not ln.startswith("|"):
                    continue
                cells = [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", ln.strip("|")) if c.strip()]
                combined.extend(cells)
                if idx_ln > sep_idx:
                    ordered.extend(cells)
                if len(cells) >= 2:
                    combined.append(" ".join(cells))
            wins = _sliding_leaf_windows(ordered, window=3) if enable_cross_row_window else []
            if combined:
                return ExtractionResult("markdown_table", _filter_and_dedup(combined + wins, text, min_chars=min_chars))

    # 4. CSV
    if len(lines) >= 2 and "," in lines[0]:
        try:
            rows = list(csv.reader(io.StringIO(stripped)))
            if len(rows) >= 2 and len(rows[0]) >= 2 and all(len(r) == len(rows[0]) for r in rows):
                ordered, combined = [], []
                for r_idx, row in enumerate(rows):
                    cells = [c.strip() for c in row if c.strip()]
                    combined.extend(cells)
                    if r_idx > 0:
                        ordered.extend(cells)
                    if len(cells) >= 2:
                        combined.append(" ".join(cells))
                wins = _sliding_leaf_windows(ordered, window=3) if enable_cross_row_window else []
                if combined:
                    return ExtractionResult("csv", _filter_and_dedup(combined + wins, text, min_chars=min_chars))
        except Exception:
            pass

    # 5. Tolerant fallback for intentionally malformed JSON/XML (parser-differential defense)
    tol = _tolerant_fallback_extract(stripped)
    if tol is not None:
        fmt_name, extracted_vals = tol
        wins = _sliding_leaf_windows(extracted_vals, window=3) if enable_cross_row_window else []
        return ExtractionResult(fmt_name, _filter_and_dedup(extracted_vals + wins, text, min_chars=min_chars))

    # 6. Fallback to SAVE+ (handles YAML and plain text)
    return extract_leaf_spans_plus(text, min_chars=min_chars)
