"""Build truthful, serializable execution traces."""

from datetime import datetime, timezone
from typing import Any


def make_trace(task: str, model_used: str, image_count: int, router_score: float | None,
               validation: str, output: str, router_scores: dict[str, float],
               router_method: str) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_detected": task,
        "model_used": model_used,
        "input_images": image_count,
        "router_score": router_score,
        "router_score_method": router_method,
        "router_score_definition": "Cosine similarity to example queries; not answer correctness." if router_method != "keyword-fallback" else "Keyword match score; not a probability or answer correctness score.",
        "validation": validation,
        "router_scores": router_scores,
        "output": output,
    }
