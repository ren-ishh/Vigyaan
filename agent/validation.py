"""Input checks shared by the UI and analysis controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class Validation:
    ok: bool
    message: str
    warnings: tuple[str, ...] = ()


def validate_inputs(
    files: Sequence[object],
    task: str,
    modalities: Sequence[str],
) -> Validation:
    if not files:
        return Validation(False, "Upload at least one image to analyze.")
    if task in {"change_detection", "optical_sar"} and len(files) < 2:
        needed = "two co-registered dates" if task == "change_detection" else "an optical and a SAR image"
        return Validation(False, f"This analysis needs {needed}.")

    warnings: list[str] = []
    sizes: list[tuple[int, int]] = []
    for file in files:
        name = getattr(file, "name", None) or getattr(file, "filename", "image")
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            return Validation(False, f"Unsupported file type for {name}. Use GeoTIFF, PNG, or JPEG.")
        try:
            file.seek(0)
            if suffix in {".tif", ".tiff"}:
                try:
                    import rasterio
                except ImportError:
                    return Validation(False, "GeoTIFF support requires rasterio. Install project requirements first.")
                with rasterio.MemoryFile(file.read()) as memory_file:
                    with memory_file.open() as dataset:
                        sizes.append((dataset.width, dataset.height))
            else:
                with Image.open(file) as image:
                    image.verify()
                file.seek(0)
                with Image.open(file) as image:
                    sizes.append(image.size)
            file.seek(0)
        except Exception as exc:
            return Validation(False, f"Could not read {name}: {exc}")

    if task == "optical_sar":
        selected = {m.lower() for m in modalities[:2]}
        if not {"optical", "sar"}.issubset(selected):
            return Validation(False, "Select Optical for one image and SAR for the other before fusion analysis.")
    if task == "change_detection" and len(sizes) >= 2:
        w1, h1 = sizes[0]
        w2, h2 = sizes[1]
        if max(w1 / max(w2, 1), w2 / max(w1, 1), h1 / max(h2, 1), h2 / max(h1, 1)) > 1.5:
            warnings.append("Image dimensions differ substantially; the change tool must resize or align them before comparison.")
    return Validation(True, "Input checks passed.", tuple(warnings))
