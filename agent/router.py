"""Explainable semantic routing for SatQuery analysis requests."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any


TOOL_EXAMPLES = {
    "vqa": [
        "What is visible in this image?",
        "How many buildings are there?",
        "What is the dominant land cover?",
        "Is there a road near the river?",
    ],
    "grounding": [
        "Highlight the water body",
        "Show me the river",
        "Point out the forest area",
        "Where are the buildings located?",
    ],
    "captioning": [
        "Describe this image",
        "Give a summary of this scene",
        "Write a caption for the satellite image",
    ],
    "change_detection": [
        "What changed between these images?",
        "Compare these two dates",
        "Has the area changed over time?",
    ],
    "optical_sar": [
        "Use optical and SAR together",
        "Combine both images to identify land cover",
        "Joint analysis of optical and radar sensors",
    ],
}

_KEYWORDS = {
    "vqa": {"what", "how many", "is there", "are there", "which", "identify"},
    "grounding": {"highlight", "locate", "where", "point out", "mark", "show me"},
    "captioning": {"describe", "caption", "summarize", "summary"},
    "change_detection": {"change", "changed", "compare", "before", "after", "different", "date"},
    "optical_sar": {"sar", "radar", "optical", "fusion", "both sensors", "joint analysis"},
}


@dataclass(frozen=True)
class Route:
    task: str
    confidence: float
    scores: dict[str, float]
    method: str


@lru_cache(maxsize=1)
def _semantic_model() -> Any | None:
    """Load the manual's MiniLM router on demand; never download at import time."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None


@lru_cache(maxsize=1)
def _example_embeddings() -> dict[str, Any] | None:
    model = _semantic_model()
    if model is None:
        return None
    return {task: model.encode(examples, normalize_embeddings=True) for task, examples in TOOL_EXAMPLES.items()}


def route_query(query: str) -> Route:
    """Route with MiniLM cosine similarity, falling back to transparent keywords."""
    model = _semantic_model()
    embeddings = _example_embeddings()
    if model is not None and embeddings is not None:
        import numpy as np

        query_embedding = model.encode(query, normalize_embeddings=True)
        scores = {
            task: float(np.asarray(query_embedding @ examples.T).max())
            for task, examples in embeddings.items()
        }
        best = max(scores, key=scores.get)
        return Route(best, scores[best], scores, "sentence-transformers/all-MiniLM-L6-v2")

    normalized = re.sub(r"[^a-z0-9 ]", " ", query.lower())
    scores = {
        task: sum(1 for phrase in phrases if phrase in normalized) / len(phrases)
        for task, phrases in _KEYWORDS.items()
    }
    # Explicit modality and pair language are strong indicators in fallback mode.
    if "sar" in normalized or "radar" in normalized:
        scores["optical_sar"] += 1.0
    if any(word in normalized for word in ("between", "before", "after", "changed", "compare")):
        scores["change_detection"] += 0.75
    if any(word in normalized for word in ("describe", "caption", "summarize", "summary")):
        scores["captioning"] += 0.75
    if any(word in normalized for word in ("highlight", "locate", "point out", "where")):
        scores["grounding"] += 0.75
    best = max(scores, key=scores.get)
    return Route(best, scores[best], scores, "keyword-fallback")
