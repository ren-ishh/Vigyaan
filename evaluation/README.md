# Vigyaan Paired-Imagery & Benchmark Evaluation Report

## 1. Checkpoint Provenance & Hashes

| Artifact | Path | Size | SHA-256 | Storage Policy |
| :--- | :--- | ---: | :--- | :--- |
| Optical–SAR Fusion Checkpoint | `models/optical_sar_fusion.pt` | 705,588,057 bytes | `50cb61893523a1c0996fa99df0f0705d213bd960cbe97a6ef7a8261675e97a98` | Local + Google Drive (**never committed to Git**) |
| Training Curve Plot | `evaluation/optical_sar_training_curve.png` | 111,341 bytes | — | Committed in `evaluation/` |
| Training Metrics JSON | `evaluation/optical_sar_training_metrics.json` | 3,851 bytes | — | Committed in `evaluation/` |
| Split Manifests | `evaluation/dataset_split_manifests.json` | — | — | Committed in `evaluation/` |
| Benchmark Report JSON | `evaluation/benchmark_metrics.json` | — | — | Committed in `evaluation/` |\n| RSVQA held-out split manifest | `models/blip_vqa_rsvqa/val_split.json` | — | — | Local + Google Drive; keep beside the fine-tuned checkpoint |

---

## 2. Dataset Split Manifests

| Benchmark | Local Directory | Splits Available | Notes |
| :--- | :--- | :--- | :--- |
| **BigEarthNet (reBEN Lithuania Summer LMDB)** | `datasets/bigearthnet_subset/` | `train`: 4,206 · `validation`: 2,418 · `test`: 2,151 (17 active classes) | Full LMDB + Parquet present locally |
| **RSVQA-LR** | `datasets/rsvqa_lr/` | 2,000 rows; image-grouped train/held-out split (1,609 / 391) | Split metadata is saved beside the fine-tuned checkpoint; keep it with the Drive artifact |
| **CDVQA** | `datasets/cdvqa/` | `CDVQA.json`: 39,686 rows | Annotation JSON present; `TEOChatlas/eval/External_images/CDVQA/*` missing (only `QFabric`, `S2Looking`, `fMoW`, `xBD` extracted) |
| **VRSBench** | `datasets/vrsbench/` | `vrsbench_250.json`: 250 entries | Annotation JSON present; PNG images (`0` files) not downloaded locally |

---

## 3. Exact Reproducible Training & Evaluation Commands

### Optical–SAR Fusion Training (Kaggle GPU T4 x2)
```bash
python scripts/train_optical_sar.py \
  --data-source lmdb \
  --max-train-samples 100000 \
  --max-val-samples 500 \
  --epochs 10 \
  --batch-size 16 \
  --unfreeze-layers 4 \
  --no-use-pos-weight
```

### Held-Out Benchmark & Demo Sample Evaluation
```bash
# BigEarthNet held-out test split (500 tiles) + demo sample export
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500

# Fine-tune RSVQA-LR BLIP-VQA (recorded run used CUDA)
python scripts/train_rsvqa.py --dataset-dir datasets/rsvqa_lr --epochs 8 --batch-size 8 --grad-accum 2 --lr 5e-5 --weight-decay 0.01 --unfreeze-vision-layers 0

# Evaluate only the recorded image-held-out split using the checkpoint and val_split.json from shared Drive
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500 --eval-rsvqa --rsvqa-limit 0 --rsvqa-model-path models/blip_vqa_rsvqa --rsvqa-heldout-only
```

---

## 4. Actual Held-Out Benchmark Metrics

### BigEarthNet Optical–SAR Fusion (`models/optical_sar_fusion.pt`)
- **Validation Before Training (Epoch 0, 500 tiles):** `label_accuracy = 0.6802`, `exact_match_accuracy = 0.0000`, `micro_f1 = 0.3171`, `macro_f1 = 0.1311`, `mAP = 0.2396`, `loss = 0.6764`
- **Validation After Training (Best Epoch 6, 500 tiles):** `label_accuracy = 0.8927`, `exact_match_accuracy = 0.2660`, `micro_f1 = 0.7422`, `macro_f1 = 0.4930`, `mAP = 0.6090`, `loss = 0.2516`
- **Held-Out `test` Split (500 tiles, threshold = 0.50):**
  - `label_accuracy`: **0.8652**
  - `exact_match_accuracy`: **0.1160**
  - `micro_f1`: **0.7142**
  - `macro_f1`: **0.4954**
  - `mAP`: **0.5892**
  - `loss`: **0.3325**

### RSVQA-LR (fine-tuned `models/blip_vqa_rsvqa`, image-held-out split, n = 391)
- `exact_match_accuracy`: **0.7391**
- `relaxed_match_accuracy`: **0.7494**
- `mean_confidence`: **0.9271**
- **Category Breakdown:**
  - `yes_no` (n = 269): **0.9554**
  - `rural_urban` (n = 5): **1.0000**
  - `numeric` counting (n = 117): **0.2308**
- Reproduce held-out evaluation using `models/blip_vqa_rsvqa/val_split.json` stored with the shared checkpoint. The split manifest is not committed because it accompanies the external model/data artifact.

### CDVQA and VRSBench Status
- **CDVQA:** Blocked on missing image files (`blocked_missing_images`). `CDVQA.json` (39,686 rows) references `TEOChatlas/eval/External_images/CDVQA/*_1.png` and `*_2.png`, which are absent from `datasets/cdvqa/eval/TEOChatlas_images/`.
- **VRSBench:** Blocked on missing image files (`blocked_missing_images`). `vrsbench_250.json` (250 entries) is present, while the PNG image files (`0` local files) have not been downloaded.

---

## 5. Demo Image Pairs (`samples/`)

- **Bi-Temporal Change Pairs (`samples/change_pair/`):**
  - `pair_01_before.png` / `pair_01_after.png` (S2Looking `1011_11`)
  - `pair_02_before.png` / `pair_02_after.png` (S2Looking `1023_13`)
  - `pair_03_before.png` / `pair_03_after.png` (xBD `guatemala-volcano_00000003`)
- **Optical + SAR Pairs (`samples/optical_sar_pair/`, BigEarthNet `test` split):**
  - `pair_01_optical.png` / `pair_01_sar.png` (`S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_32`)
  - `pair_02_optical.png` / `pair_02_sar.png` (`S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_24`)
  - `pair_03_optical.tif` / `pair_03_sar.tif` (`S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_35` — 3-band `uint16` optical GeoTIFF + 1-band `float32` Sentinel-1 SAR GeoTIFF)
