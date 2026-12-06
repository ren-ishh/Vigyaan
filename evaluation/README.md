# Vigyaan Paired-Imagery & Benchmark Evaluation Report

## 1. Checkpoint Provenance & Hashes

| Artifact | Path | Size | SHA-256 | Storage Policy |
| :--- | :--- | ---: | :--- | :--- |
| Optical–SAR Fusion Checkpoint | `models/optical_sar_fusion.pt` | 705,586,585 bytes | `951c197b7b674e75bf34dc20baf5d2ab8e6849746d4b14493bed3bc86aa2b2c8` | Local + Google Drive (**never committed to Git**) |
| Training Curve Plot | `evaluation/optical_sar_training_curve.png` | 111,341 bytes | — | Committed in `evaluation/` |
| Training Metrics JSON | `evaluation/optical_sar_training_metrics.json` | 3,851 bytes | — | Committed in `evaluation/` |
| Split Manifests | `evaluation/dataset_split_manifests.json` | — | — | Committed in `evaluation/` |
| Benchmark Report JSON | `evaluation/benchmark_metrics.json` | — | — | Committed in `evaluation/` |

---

## 2. Dataset Split Manifests

| Benchmark | Local Directory | Splits Available | Notes |
| :--- | :--- | :--- | :--- |
| **BigEarthNet (reBEN Lithuania Summer LMDB)** | `datasets/bigearthnet_subset/` | `train`: 4,206 · `validation`: 2,418 · `test`: 2,151 (17 active classes) | Full LMDB + Parquet present locally |
| **RSVQA-LR** | `datasets/rsvqa_lr/` | `validation`: 2,000 (`dmarsili/RSVQA-LR-2k`) | Images + Q&A present locally |
| **CDVQA** | `datasets/cdvqa/` | `CDVQA.json`: 39,686 rows | Annotation JSON present; `TEOChatlas/eval/External_images/CDVQA/*` missing (only `QFabric`, `S2Looking`, `fMoW`, `xBD` extracted) |
| **VRSBench** | `datasets/vrsbench/` | `vrsbench_250.json`: 250 entries | Annotation JSON present; PNG images (`0` files) not downloaded locally |

---

## 3. Exact Reproducible Training & Evaluation Commands

### Optical–SAR Fusion Training (Kaggle GPU T4 x2)
```bash
python scripts/train_optical_sar.py \
  --data-source lmdb \
  --max-train-samples 2500 \
  --max-val-samples 500 \
  --epochs 8 \
  --batch-size 32
```

### Held-Out Benchmark & Demo Sample Evaluation
```bash
# BigEarthNet held-out test split (500 tiles) + demo sample export
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500

# Include RSVQA-LR BLIP-VQA evaluation (requires internet/HF cache for Salesforce/blip-vqa-base)
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500 --eval-rsvqa --rsvqa-limit 100
```

---

## 4. Actual Held-Out Benchmark Metrics

### BigEarthNet Optical–SAR Fusion (`models/optical_sar_fusion.pt`)
- **Validation Before Training (Epoch 0, 500 tiles):** `label_accuracy = 0.5758`, `exact_match_accuracy = 0.0000`, `micro_f1 = 0.2475`, `macro_f1 = 0.1229`, `mAP = 0.2347`, `loss = 0.6892`
- **Validation After Training (Best Epoch 4, 500 tiles):** `label_accuracy = 0.8972`, `exact_match_accuracy = 0.2700`, `micro_f1 = 0.7456`, `macro_f1 = 0.4748`, `mAP = 0.6010`, `loss = 0.2318`
- **Held-Out `test` Split (500 tiles, threshold = 0.50):**
  - `label_accuracy`: **0.8571**
  - `exact_match_accuracy`: **0.1060**
  - `micro_f1`: **0.6909**
  - `macro_f1`: **0.4552**
  - `mAP`: **0.5495**
  - `loss`: **0.3153**

### RSVQA-LR (`Salesforce/blip-vqa-base`, `dmarsili/RSVQA-LR-2k` validation split, n = 100)
- `exact_match_accuracy`: **0.2700**
- `relaxed_match_accuracy`: **0.2900**
- `mean_confidence`: **0.6650**
- **Category Breakdown:**
  - `rural_urban` (n = 2): **1.0000**
  - `yes_no` (n = 58): **0.4138**
  - `numeric` counting (n = 40): **0.0250** (zero-shot BLIP-VQA limitation on exact object counts in low-resolution tiles)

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
