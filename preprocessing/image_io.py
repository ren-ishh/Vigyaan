"""Load common image formats into consistent RGB previews and tensors."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def _scale_band(band: np.ndarray) -> np.ndarray:
    """Percentile stretch a multispectral band for a display-oriented preview."""
    values = band.astype(np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = np.percentile(values[finite], (2, 98))
    if high <= low:
        high = low + 1
    return np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def load_rgb(data: bytes, filename: str) -> Image.Image:
    """Return an RGB display image; GeoTIFF uses first three bands or repeats one band.

    This is a visual preview conversion, not scientifically calibrated reflectance
    preprocessing. Keep raw values for quantitative analyses.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in {".tif", ".tiff"}:
        import rasterio
        from rasterio.io import MemoryFile

        with MemoryFile(data) as memory_file:
            with memory_file.open() as dataset:
                count = dataset.count
                if count == 0:
                    raise ValueError("GeoTIFF has no raster bands.")
                indexes = [1, 2, 3] if count >= 3 else [1]
                bands = dataset.read(indexes, masked=True)
                arrays = [_scale_band(np.asarray(band.astype(np.float32).filled(np.nan))) for band in bands]
                if len(arrays) == 1:
                    arrays *= 3
                rgb = np.stack(arrays[:3], axis=-1)
                return Image.fromarray(rgb, mode="RGB")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB").copy()


def resize_pair(image_a: Image.Image, image_b: Image.Image, size: tuple[int, int] = (224, 224)) -> tuple[Image.Image, Image.Image]:
    """Resize a pair to a common model input size with a high-quality filter."""
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image_a.convert("RGB").resize(size, resampling), image_b.convert("RGB").resize(size, resampling)
