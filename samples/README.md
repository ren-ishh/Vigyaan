# Sample inputs

These folders hold small demo images only. Keep raw datasets, model checkpoints, and large exports out of Git.

Shared Google Drive location: `SatQuery_Shared_Artifacts/samples/`

| Folder | Contents | Status |
| --- | --- | --- |
| `samples/optical/` | Single-image VQA, captioning, and grounding samples (`.png`, `.jpg`, `.tif`) | Waiting for final curated images from the shared Drive; `.gitkeep` keeps the folder in Git |
| `samples/change_pair/` | Aligned before/after pairs named `pair_XX_before.*` and `pair_XX_after.*` | Populated from S2Looking and xBD demo pairs |
| `samples/optical_sar_pair/` | Aligned optical/SAR pairs named `pair_XX_optical.*` and `pair_XX_sar.*` | Populated from BigEarthNet test tiles, including one GeoTIFF pair |

## Adding images

1. Copy the curated files from `SatQuery_Shared_Artifacts/samples/` into the matching folder.
2. Keep pairs aligned and use the `pair_XX_*` naming convention.
3. Record provenance in `samples/samples_manifest.json` when adding or replacing a demo pair.
4. Do not commit datasets, `.env` files, or model weights (`models/*.pt`).

Tests do not depend on these folders being populated: `tests/test_pipeline.py` generates small in-memory PNGs with Pillow and uses the committed change/fusion demo pairs only for manual smoke tests.
