"""Paired-image change analysis and optical–SAR fusion entry point."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from agent.tools.model_cache import load_blip_models, load_clip_model
from preprocessing.image_io import load_rgb


def compare_changes(data_a: bytes, filename_a: str, data_b: bytes, filename_b: str,
                    grid_size: int = 8) -> dict[str, Any]:
    """Compare aligned CLIP patch features and caption the strongest difference."""
    import torch

    processor, model, device = load_clip_model()
    image_a, image_b = load_rgb(data_a, filename_a), load_rgb(data_b, filename_b)
    width, height = image_b.size
    image_a = image_a.resize((width, height), Image.Resampling.LANCZOS)
    cells_a, cells_b, boxes = [], [], []
    cell_w, cell_h = width / grid_size, height / grid_size
    for row in range(grid_size):
        for col in range(grid_size):
            box = (round(col * cell_w), round(row * cell_h),
                   round((col + 1) * cell_w), round((row + 1) * cell_h))
            boxes.append(box)
            cells_a.append(image_a.crop(box))
            cells_b.append(image_b.crop(box))
    with torch.inference_mode():
        inputs_a = processor(images=cells_a, return_tensors="pt").to(device)
        inputs_b = processor(images=cells_b, return_tensors="pt").to(device)
        features_a = torch.nn.functional.normalize(model.get_image_features(**inputs_a), dim=-1)
        features_b = torch.nn.functional.normalize(model.get_image_features(**inputs_b), dim=-1)
        distances = torch.linalg.vector_norm(features_a - features_b, dim=-1).cpu().numpy()
    threshold = float(distances.mean() + distances.std())
    changed = distances > threshold
    overlay = image_b.convert("RGBA")
    tint = Image.new("RGBA", overlay.size, (255, 40, 30, 0))
    tint_draw = ImageDraw.Draw(tint)
    for is_changed, box in zip(changed, boxes):
        if is_changed:
            tint_draw.rectangle(box, fill=(255, 40, 30, 90))
    overlay = Image.alpha_composite(overlay, tint).convert("RGB")
    answer = f"Feature differences flagged {int(changed.sum())} of {len(changed)} grid regions. This is a visual-change signal, not a semantic claim about what changed."
    if changed.any():
        index = int(distances.argmax())
        blip_processor, _, caption_model = load_blip_models()
        with torch.inference_mode():
            captions = []
            for crop in (cells_a[index], cells_b[index]):
                encoded = blip_processor(crop, return_tensors="pt").to(device)
                sequence = caption_model.generate(**encoded, max_new_tokens=40)
                captions.append(blip_processor.decode(sequence[0], skip_special_tokens=True))
        answer += f" Highest-distance patch captions: earlier image: {captions[0]}; later image: {captions[1]}. Captions are model-generated and may be inaccurate."
    return {"answer": answer,
            "confidence": float(distances[changed].mean()) if changed.any() else 0.0,
            "confidence_definition": "Mean normalized CLIP feature distance in flagged regions; higher indicates visual feature difference, not change-class certainty.",
            "evidence_image": overlay,
            "change_scores": distances.reshape(grid_size, grid_size).tolist(),
            "threshold": threshold}


def fuse_optical_sar(*args: Any, **kwargs: Any) -> dict[str, Any]:
    raise RuntimeError("Optical–SAR inference needs the trained BigEarthNet fusion checkpoint; no checkpoint is present yet.")
