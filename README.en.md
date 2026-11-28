[Türkçe](README.md) | **English**

# Small Object Detection & Failure Analysis in Drone Imagery (VisDrone2019-DET)

Objects in drone imagery are predominantly tiny and densely packed. This project quantifies **where and why** a standard `yolo11n` (`imgsz=640`) baseline fails through structured error analysis, and consolidates SHA-256 data-leakage verification, from-scratch preprocessing validation, `IoU → GIoU → CIoU` loss analysis, and a `PyTorch → ONNX` CPU deployment benchmark into a single reproducible pipeline.

## Headline Results

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Small Object Ratio (`<32 px`)** | **`60.5%`** | `26.0%` of `343,204` train objects are `<16 px` |
| **Cross-Split Leakage (SHA-256)** | **`0`** | Zero overlap across `8,629` `train / val / test-dev` images |
| **Baseline `mAP50-95` / `mAP50`** | **`0.1635` / `0.2909`** | `yolo11n`, `imgsz=640`, 30 epochs (Colab GPU, `70.55 min`) |
| **Share of `<32 px` in Missed Objects** | **`84.4%`** | Recall is `87.3%` for `>96 px` vs. **`12.6%`** for `<16 px` |
| **CPU Latency (`p50`, `.pt` vs `.onnx`)** | **`89.9 ms` vs `149.8 ms`** | Unaccelerated `CPUExecutionProvider` is `0.6x` (needs OpenVINO/TensorRT) |

---

## 1. Dataset & Small Object Problem (VisDrone2019-DET)

- **Splits:** `train` (`6,471`), `val` (`548`), `test-dev` (`1,610`) — `8,629` images total, `10` classes.
- **Train annotation stats:** `343,204` valid objects, `10,345` `ignored regions` (`score=0`).
- Average **`53.0`** objects per image (median `42`, max `902`).
- Smallest classes: `people` (median `16.5 px`, `<32 px: 86.9%`) and `pedestrian` (median `17.7 px`, `<32 px: 82.2%`).

![VisDrone Data Analysis](results/data_stats.png)

---

## 2. Data Hygiene & From-Scratch Preprocessing

- **Leakage Audit (`src/make_manifest.py`):** Computed `SHA-256` hashes for all images ([splits_manifest.csv](results/splits_manifest.csv)). Cross-split duplicates: **`0`** (`2` intra-split duplicates in `train`, `1` in `val`).
- **Format Conversion (`src/visdrone_to_yolo.py`):** Filtered out `score=0` (`ignored region`) and `category=11` (`others`); visually verified on a `20`-image grid (`5x4`).
- **Custom Preprocessing (`src/preprocess.py`):** Implemented `letterbox`, `to_tensor` (`BGR→RGB`, `HWC→CHW`, `float32`, `contiguous`), and `unletterbox_boxes` from scratch, verified with `pytest` (`<1e-4 px` round-trip error). Intentionally swapping `BGR/RGB` silently dropped detections on a sample `val` image from **`9 → 5`**.

![Preprocessing and BGR/RGB Check](results/preprocess_check.png)

---

## 3. Baseline Training (`e005_baseline`)

| exp_id | Model | imgsz | Epochs | mAP50-95 | mAP50 | CPU p50 (ms) | Time (min) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `e005_baseline` | `yolo11n.pt` | `640` | `30` | **`0.1635`** | **`0.2909`** | `102.95` | `70.55` |

- **Strongest classes:** `car` (`0.4667`), `bus` (`0.2662`), `van` (`0.2169`).
- **Weakest classes:** `bicycle` (`0.0268`), `awning-tricycle` (`0.0530`), `people` (`0.0743`).

| Training Curves | Per-Class AP50-95 |
| :---: | :---: |
| ![Training Curves](results/training/e005_baseline_curves.png) | ![Per-Class AP](results/training/e005_baseline_class_ap.png) |

---

## 4. Failure & Error Analysis (`548` Val Images, `conf=0.25`, `IoU=0.5`)

Predictions were matched 1-to-1 against ground truth (`667` predictions inside `ignored regions` were excluded from false positives):

- **TP:** `15,635` | **FN (Missed):** `23,124`
- **FP Breakdown:** Localization (`0.1 < IoU < 0.5`): `2,948` · Background (`IoU <= 0.1`): `2,753` · Wrong class (`IoU >= 0.5`): `3,318`
- **`84.4%` of all missed objects are `<32 px`.**

| Object Size | Total GT | Matched (TP) | Recall (%) |
| :--- | ---: | ---: | ---: |
| `<16 px` | `11,950` | `1,503` | **`12.6%`** |
| `16–32 px` | `14,625` | `5,566` | **`38.1%`** |
| `32–96 px` | `11,116` | `7,634` | **`68.7%`** |
| `>96 px` | `1,068` | `932` | **`87.3%`** |

| Error Breakdown & Size Recall | Worst Missed Example (FN=216) |
| :---: | :---: |
| ![Error Analysis](results/error_analysis.png) | ![Worst Missed Example](results/missed_examples/01_fn216_0000295_02400_d_0000033.jpg) |

*(Right image: Green = TP, Blue = missed FN, Red = FP.)*

---

## 5. Box Loss Ablation (`IoU → GIoU → CIoU`) & ONNX Benchmark

### Box Loss Evolution (`src/box_losses.py`)
For disjoint boxes, `IoU` loss saturates at `1.0` with zero gradient while `GIoU`/`CIoU` provide directional signal; for nested boxes with offset centers or mismatched aspect ratios, only `CIoU` penalizes the mismatch.

![Box Losses](results/box_losses.png)

### PyTorch (`.pt`) vs. ONNX (`.onnx`) CPU Benchmark (`src/export_onnx.py`)

| Format | Size (MB) | CPU p50 (ms) | CPU p95 (ms) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| PyTorch (`.pt`) | `5.23` | `89.90` | `174.52` | FP16 weights, Intel oneDNN on CPU |
| ONNX (`.onnx`) | `10.18` | `149.76` | `254.40` | FP32 export (`CPUExecutionProvider`) |

![ONNX Benchmark](results/onnx_benchmark.png)

> **Note:** Raw `ONNXRuntime CPUExecutionProvider` is slower than PyTorch's Intel oneDNN backend on CPU. Here, ONNX serves as a portable, PyTorch-free (`~15 MB` runtime / C++ compatible) intermediate representation for `OpenVINO`, `TensorRT`, or `INT8 quantization`.

---

## 6. Project Structure & Reproducibility

```text
p01_kucuk_nesne/
├─ configs/         # Experiment YAML configs (e005_baseline.yaml, e007_cls_weight.yaml)
├─ src/             # download_data, analyze_data, visdrone_to_yolo, make_manifest,
│                   # preprocess, check_preprocess, train, error_analysis, box_losses, export_onnx
├─ tests/           # pytest unit tests (test_letterbox.py)
└─ results/         # Plots, experiments.csv, manifest, failure examples
```

```powershell
# Setup & tests
uv sync
uv run ruff check .
uv run pytest -q

# Data prep & analysis
uv run python -m src.download_data
uv run python -m src.analyze_data
uv run python -m src.visdrone_to_yolo
uv run python -m src.make_manifest

# Training, error analysis & ONNX export
uv run python -m src.train --config configs/e005_baseline.yaml
uv run python -m src.error_analysis
uv run python -m src.export_onnx
```
