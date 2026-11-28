# Proje 1 — Küçük Nesne Tespiti ve Hata Analizi (VisDrone2019-DET)

## İddia
Drone görüntülerinde nesnelerin **%60.5**'i `<32 px` boyutundadır (`%26.0`'ı `<16 px`). Standart `yolo11n` (`imgsz=640`) baseline'ının kaçırdığı nesnelerin **%84.4**'ünün küçük nesneler olduğu hata analiziyle kanıtlanmış, `IoU → GIoU → CIoU` kayıp davranışları ve `PyTorch (.pt) → ONNX (.onnx)` dağıtım maliyeti ölçülmüştür.

## Ana Bulgular
- **Veri Analizi (`6,471` train görüntüsü, `343,204` nesne):** `<32 px` oranı **%60.5** (`people` medyan `16.5 px`, `pedestrian` medyan `17.7 px`).
- **Sızıntı Kontrolü (`8,629` görüntü):** `train / val / test-dev` bölmeleri arası SHA-256 kesişimi **0**.
- **Ön İşleme Doğrulama:** Sıfırdan yazılan `letterbox` / `unletterbox_boxes` testlerden geçti; `BGR/RGB` kanal sırası ters verildiğinde örnek görüntüde tespit sayısı `9 → 5`'e düştü.
- **Hata Analizi (`548` val görüntüsü):** `>96 px` nesnelerde recall **%87.3** iken `<16 px` nesnelerde **%12.6**'ya düşüyor. Kaçırılanların **%84.4**'ü `<32 px`.

## Deney Tablosu

| exp_id | Değişen | mAP50-95 | mAP50 | CPU p50 (ms) | Not |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `e005_baseline` | `yolo11n`, `imgsz=640`, 30 ep | `0.1635` | `0.2909` | `102.95` | Colab GPU, `70.55 dk` |

## ONNX Dağıtım Kıyası (`e005_baseline`, CPU)

| Format | Boyut (MB) | CPU p50 (ms) | CPU p95 (ms) | Not |
| :--- | :---: | :---: | :---: | :--- |
| PyTorch (`.pt`) | `5.23` | `89.90` | `174.52` | FP16 ağırlık, Intel CPU'da oneDNN |
| ONNX (`.onnx`) | `10.18` | `149.76` | `254.40` | FP32 export (`CPUExecutionProvider`) |
