"""BLIP visual question answering/captioning and CLIP patch grounding."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from preprocessing.image_io import load_rgb
from agent.tools.model_cache import load_blip_models, load_clip_model


def answer_question(data: bytes, filename: str, question: str) -> dict[str, Any]:
    import torch

    processor, model, _ = load_blip_models()
    image = load_rgb(data, filename)
    encoded = processor(image, question, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        generated = model.generate(**encoded, max_new_tokens=40, do_sample=False,
                                   return_dict_in_generate=True, output_scores=True)
    text = processor.decode(generated.sequences[0], skip_special_tokens=True)
    confidence = None
    if generated.scores:
        token_ids = generated.sequences[0, -len(generated.scores):]
        token_probabilities = [score[0].softmax(-1)[token_id].item()
                               for score, token_id in zip(generated.scores, token_ids)]
        confidence = float(np.mean(token_probabilities))
    return {"answer": text, "confidence": confidence,
            "confidence_definition": "Mean generated-token probability; not calibrated answer correctness.",
            "evidence_image": image}


def caption_image(data: bytes, filename: str) -> dict[str, Any]:
    import torch

    processor, _, model = load_blip_models()
    image = load_rgb(data, filename)
    encoded = processor(image, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        sequence = model.generate(**encoded, max_new_tokens=50, do_sample=False,
                                  return_dict_in_generate=True, output_scores=True)
    caption = processor.decode(sequence.sequences[0], skip_special_tokens=True)
    return {"answer": caption, "confidence": None,
            "confidence_definition": "Not reported; caption generation score is not calibrated.",
            "evidence_image": image}


def ground_query(data: bytes, filename: str, query: str, grid_size: int = 8) -> dict[str, Any]:
    import torch

    processor, model, device = load_clip_model()
    image = load_rgb(data, filename)
    width, height = image.size
    cell_w, cell_h = width / grid_size, height / grid_size
    patches: list[Image.Image] = []
    boxes: list[tuple[int, int, int, int]] = []
    for row in range(grid_size):
        for col in range(grid_size):
            box = (round(col * cell_w), round(row * cell_h),
                   round((col + 1) * cell_w), round((row + 1) * cell_h))
            boxes.append(box)
            patches.append(image.crop(box))
    inputs = processor(text=[query], images=patches, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        similarities = outputs.logits_per_image[:, 0].softmax(dim=0).detach().cpu().numpy()
    best_index = int(similarities.argmax())
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(boxes[best_index], outline=(255, 54, 40), width=max(3, width // 180))
    return {"answer": f"Most relevant patch highlighted for: {query}",
            "confidence": float(similarities[best_index]),
            "confidence_definition": "Highest CLIP softmax score across the image grid; patch relevance, not object-detection confidence.",
            "evidence_image": overlay, "box_xyxy": boxes[best_index],
            "grid_scores": similarities.reshape(grid_size, grid_size).tolist()}
