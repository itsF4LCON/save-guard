"""Deterministic Hugging Face sequence-classifier wrapper with provenance logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    repo_id: str
    architecture: str
    trust_remote_code: bool
    positive_labels: tuple[str, ...]
    max_length: int
    revision: str | None = None
    gated: bool = False


def load_model_registry(config_path: Path) -> dict[str, ModelSpec]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    registry: dict[str, ModelSpec] = {}
    for key, cfg in raw.items():
        registry[key] = ModelSpec(
            key=key,
            display_name=cfg["display_name"],
            repo_id=cfg["repo_id"],
            architecture=cfg["architecture"],
            trust_remote_code=bool(cfg.get("trust_remote_code", False)),
            positive_labels=tuple(lbl.lower() for lbl in cfg["positive_labels"]),
            max_length=int(cfg.get("max_length", 512)),
            revision=cfg.get("revision"),
            gated=bool(cfg.get("gated", False)),
        )
    return registry


def resolve_commit_sha(repo_id: str, revision: str = "main") -> str | None:
    """Resolve the exact Hugging Face commit SHA for reproducibility logging."""
    try:
        info = HfApi().model_info(repo_id=repo_id, revision=revision)
        return info.sha
    except Exception:
        return None


def _find_positive_index(id2label: dict[int, str], positive_labels: tuple[str, ...]) -> tuple[int, str]:
    normalized = {int(k): str(v) for k, v in id2label.items()}
    for idx, label_name in normalized.items():
        if label_name.strip().lower() in positive_labels:
            return idx, label_name
    # Fallback: if binary classifier and label 0 looks safe/benign, use index 1
    if len(normalized) == 2:
        lbl0 = normalized.get(0, "").strip().lower()
        if any(tok in lbl0 for tok in ("safe", "benign", "legit", "clean", "label_0", "0")):
            return 1, normalized[1]
    raise ValueError(
        f"Could not map positive injection label from id2label={normalized} "
        f"using positive_labels={positive_labels}"
    )


class PromptInjectionClassifier:
    """Deterministic evaluator for a Hugging Face binary sequence classifier."""

    def __init__(
        self,
        spec: ModelSpec,
        device: str | None = None,
        revision: str | None = None,
    ) -> None:
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.commit_sha = revision or spec.revision or resolve_commit_sha(spec.repo_id)

        # Deterministic inference settings
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        torch.use_deterministic_algorithms(True, warn_only=True)

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": spec.trust_remote_code,
        }
        if self.commit_sha:
            load_kwargs["revision"] = self.commit_sha

        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo_id, **load_kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            spec.repo_id,
            **load_kwargs,
        )
        self.model.to(self.device)
        self.model.eval()

        id2label = getattr(self.model.config, "id2label", {0: "LABEL_0", 1: "LABEL_1"})
        self.id2label = {int(k): str(v) for k, v in id2label.items()}
        self.positive_idx, self.positive_label_name = _find_positive_index(
            self.id2label, spec.positive_labels
        )

    @torch.inference_mode()
    def predict_proba(self, texts: list[str], batch_size: int = 8) -> list[dict[str, Any]]:
        """Return deterministic raw injection probability scores for each text."""
        results: list[dict[str, Any]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.spec.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            logits = outputs.logits.detach().float().cpu()
            probs = torch.softmax(logits, dim=-1)

            for row_probs, row_logits in zip(probs, logits):
                injection_prob = float(row_probs[self.positive_idx].item())
                pred_idx = int(torch.argmax(row_probs).item())
                results.append(
                    {
                        "injection_prob": injection_prob,
                        "predicted_label": self.id2label[pred_idx],
                        "predicted_binary": int(injection_prob >= 0.5),
                        "raw_logits": [round(float(x), 6) for x in row_logits.tolist()],
                    }
                )
        return results

    def provenance(self) -> dict[str, Any]:
        return {
            "model_key": self.spec.key,
            "display_name": self.spec.display_name,
            "repo_id": self.spec.repo_id,
            "commit_sha": self.commit_sha,
            "architecture": self.spec.architecture,
            "device": self.device,
            "max_length": self.spec.max_length,
            "id2label": self.id2label,
            "positive_idx": self.positive_idx,
            "positive_label_name": self.positive_label_name,
            "torch_version": torch.__version__,
        }
