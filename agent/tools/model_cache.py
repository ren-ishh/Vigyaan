"""Lazy, process-wide loading for the pretrained specialist models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
BLIP_VQA_LORA_DIR = ROOT_DIR / "models" / "blip_vqa_lora"


@lru_cache(maxsize=1)
def load_blip_models() -> tuple[Any, Any, Any]:
    import torch
    from transformers import BlipForConditionalGeneration, BlipForQuestionAnswering, BlipProcessor

    processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    vqa = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    if BLIP_VQA_LORA_DIR.exists() and any(BLIP_VQA_LORA_DIR.iterdir()):
        from peft import PeftModel

        vqa = PeftModel.from_pretrained(vqa, str(BLIP_VQA_LORA_DIR))
    caption = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, vqa.to(device).eval(), caption.to(device).eval()


@lru_cache(maxsize=1)
def load_clip_model() -> tuple[Any, Any, str]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    checkpoint = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(checkpoint)
    model = CLIPModel.from_pretrained(checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model.to(device).eval(), device
