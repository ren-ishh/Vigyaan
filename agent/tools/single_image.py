"""BLIP visual question answering/captioning and CLIP patch grounding."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from preprocessing.image_io import ImageSource, load_rgb
from agent.tools.model_cache import load_blip_models, load_clip_model

VQA_CONFIDENCE_DEFINITION = "Mean softmax probability across generated BLIP-VQA answer tokens."
CAPTION_CONFIDENCE_DEFINITION = (
    "Mean softmax probability across generated BLIP-image-captioning tokens; "
    "reflects token-level generation likelihood, not semantic caption accuracy."
)
_TIFF_SUFFIXES = {".tif", ".tiff"}


def _encode_png_data_url(image: Image.Image) -> str:
    """Encode an RGB PIL image as a base64 PNG data URL."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _load_image_and_evidence(
    source: ImageSource | Image.Image,
    filename: str | None = None,
) -> tuple[Image.Image, str]:
    """Load an RGB PIL image and return (image, path-or-base64-PNG evidence string)."""
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
        return image, _encode_png_data_url(image)

    image = load_rgb(source, filename)
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() not in _TIFF_SUFFIXES:
        return image, str(source)
    return image, _encode_png_data_url(image)


def _generate_with_token_confidence(
    processor: Any,
    model: Any,
    encoded: Any,
    *,
    max_new_tokens: int,
) -> tuple[str, float]:
    """Run deterministic BLIP generation and return (decoded text, mean token softmax probability)."""
    import torch

    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    text = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
    confidence = 0.0
    if generated.scores:
        token_ids = generated.sequences[0, -len(generated.scores):]
        token_probabilities = [
            score[0].float().softmax(dim=-1)[int(token_id)].item()
            for score, token_id in zip(generated.scores, token_ids)
        ]
        if token_probabilities:
            confidence = float(np.clip(np.mean(token_probabilities), 0.0, 1.0))
    return text, confidence


def _execute_vqa(image: Image.Image, question: str) -> tuple[str, float]:
    """Run BLIP-VQA inference and return (answer, mean token softmax probability)."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must be a non-empty string.")

    processor, model, _ = load_blip_models()
    device = next(model.parameters()).device
    encoded = processor(image, cleaned_question, return_tensors="pt").to(device)
    return _generate_with_token_confidence(processor, model, encoded, max_new_tokens=40)


def run_vqa(
    image_or_data: ImageSource | Image.Image,
    question_or_filename: str,
    question: str | None = None,
) -> dict[str, Any]:
    """Answer a question on a single optical image using Salesforce/blip-vqa-base."""
    if question is not None:
        source: ImageSource | Image.Image = image_or_data
        filename: str | None = question_or_filename
        resolved_question = question
    else:
        source = image_or_data
        filename = None
        resolved_question = question_or_filename

    image, evidence_image = _load_image_and_evidence(source, filename)
    answer, confidence = _execute_vqa(image, resolved_question)
    return {
        "answer": answer,
        "evidence_image": evidence_image,
        "confidence": confidence,
        "confidence_definition": VQA_CONFIDENCE_DEFINITION,
    }


def answer_question(data: bytes, filename: str, question: str) -> dict[str, Any]:
    """Backend-compatible VQA wrapper returning a PIL image for API PNG serialization."""
    image = load_rgb(data, filename)
    answer, confidence = _execute_vqa(image, question)
    return {
        "answer": answer,
        "confidence": confidence,
        "confidence_definition": VQA_CONFIDENCE_DEFINITION,
        "evidence_image": image,
    }


def run_captioning(
    image_or_data: ImageSource | Image.Image,
    filename: str | None = None,
) -> dict[str, Any]:
    """Generate a scene caption using Salesforce/blip-image-captioning-base with token confidence."""
    image, evidence_image = _load_image_and_evidence(image_or_data, filename)
    processor, _, model = load_blip_models()
    device = next(model.parameters()).device
    encoded = processor(image, return_tensors="pt").to(device)
    caption, confidence = _generate_with_token_confidence(processor, model, encoded, max_new_tokens=50)
    return {
        "answer": caption,
        "evidence_image": evidence_image,
        "confidence": confidence,
        "confidence_definition": CAPTION_CONFIDENCE_DEFINITION,
    }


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
