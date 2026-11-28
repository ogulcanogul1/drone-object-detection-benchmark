**Türkçe** | [English](README.en.md)

# Drone Görüntülerinde Küçük Nesne Tespiti ve Hata Analizi (VisDrone2019-DET)

Drone görüntülerinde nesnelerin büyük çoğunluğu çok küçüktür ve yoğun sahnelerde iç içe geçer. Bu projede standart bir `yolo11n` (`imgsz=640`) baseline'ının neden ve nerede başarısız olduğu **sayısal hata analiziyle** kanıtlanmış; veri sızıntısı denetimi, sıfırdan ön işleme doğrulaması, `IoU → GIoU → CIoU` kayıp analizi ve `PyTorch → ONNX` CPU dağıtım kıyası tek bir tekrarlanabilir boru hattında toplanmıştır.

## Öne Çıkan Sonuçlar (Headline Metrics)

| Metrik | Değer | Açıklama |
| :--- | :---: | :--- |
| **Küçük Nesne Oranı (`<32 px`)** | **`%60.5`** | `343,204` train nesnesinin `%26.0`'ı `<16 px` |
| **Bölme Sızıntısı (SHA-256)** | **`0`** | `8,629` görüntüde `train / val / test-dev` kesişimi yok |
| **Baseline `mAP50-95` / `mAP50`** | **`0.1635` / `0.2909`** | `yolo11n`, `imgsz=640`, 30 epoch (Colab GPU, `70.55 dk`) |
| **Kaçırılan Nesnelerde `<32 px` Payı** | **`%84.4`** | Büyük nesnede (`>96 px`) recall `%87.3`, `<16 px`'de **`%12.6`** |
| **CPU Gecikmesi (`p50`, `.pt` vs `.onnx`)** | **`89.9 ms` vs `149.8 ms`** | Hızlandırıcısız `CPUExecutionProvider` ile ONNX `0.6x` (OpenVINO/TensorRT gerekir) |

---

## 1. Veri Seti ve Küçük Nesne Problemi (VisDrone2019-DET)

- **Bölme:** `train` (`6,471`), `val` (`548`), `test-dev` (`1,610`) — toplam `8,629` görüntü, `10` sınıf.
- **Train etiket istatistiği:** `343,204` geçerli nesne, `10,345` `ignored region` (`score=0`).
- Görüntü başına ortalama **`53.0`** nesne (medyan `42`, maksimum `902`).
- En küçük sınıflar: `people` (medyan `16.5 px`, `<32 px: %86.9`) ve `pedestrian` (medyan `17.7 px`, `<32 px: %82.2`).

![VisDrone Veri Analizi](results/data_stats.png)

---

## 2. Veri Hijyeni ve Sıfırdan Ön İşleme

- **Sızıntı Denetimi (`src/make_manifest.py`):** Tüm bölmelerdeki görüntülerin `SHA-256` özeti çıkarıldı ([splits_manifest.csv](results/splits_manifest.csv)). Bölmeler arası birebir kopya sayısı **`0`**; `train` içinde `2`, `val` içinde `1` iç kopya tespit edildi.
- **Format Dönüşümü (`src/visdrone_to_yolo.py`):** `score=0` (`ignored region`) ve `category=11` (`others`) eğitim etiketlerinden çıkarıldı; rastgele `20` görüntüde yeşil/kırmızı kutu ızgarasıyla doğrulandı.
- **Sıfırdan Ön İşleme (`src/preprocess.py`):** `letterbox`, `to_tensor` (`BGR→RGB`, `HWC→CHW`, `float32`, `contiguous`) ve `unletterbox_boxes` sıfırdan yazılıp `pytest` ile (`<1e-4 px` geri dönüşüm hatası) doğrulandı. `BGR/RGB` kanal sırası bilerek ters verildiğinde örnek `val` görüntüsünde tespit sayısı sessizce **`9 → 5`**'e düştü.

![Ön İşleme ve BGR/RGB Hatası](results/preprocess_check.png)

---

## 3. Baseline Eğitimi (`e005_baseline`)

| exp_id | Model | imgsz | Epoch | mAP50-95 | mAP50 | CPU p50 (ms) | Süre (dk) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `e005_baseline` | `yolo11n.pt` | `640` | `30` | **`0.1635`** | **`0.2909`** | `102.95` | `70.55` |

- **Güçlü sınıflar:** `car` (`0.4667`), `bus` (`0.2662`), `van` (`0.2169`).
- **Zayıf sınıflar:** `bicycle` (`0.0268`), `awning-tricycle` (`0.0530`), `people` (`0.0743`).

| Eğitim Eğrileri | Sınıf Başına AP50-95 |
| :---: | :---: |
| ![Eğitim Eğrileri](results/training/e005_baseline_curves.png) | ![Sınıf AP](results/training/e005_baseline_class_ap.png) |

---

## 4. Hata Analizi (`548` Val Görüntüsü, `conf=0.25`, `IoU=0.5`)

Modelin neden düşük `mAP` aldığını ayırmak için tahminler GT kutularıyla 1-1 eşleştirildi (`ignored region` içine düşen `667` tahmin yanlış alarm sayılmadı):

- **TP:** `15,635` | **FN (Kaçırılan):** `23,124`
- **FP Kırılımı:** Konum (`0.1 < IoU < 0.5`): `2,948` · Arka plan (`IoU <= 0.1`): `2,753` · Yanlış sınıf (`IoU >= 0.5`): `3,318`
- **Kaçırılan tüm nesnelerin `%84.4`'ü `<32 px` boyutundadır.**

| Nesne Boyutu | Toplam GT | Yakalanan (TP) | Recall (%) |
| :--- | ---: | ---: | ---: |
| `<16 px` | `11,950` | `1,503` | **`%12.6`** |
| `16–32 px` | `14,625` | `5,566` | **`%38.1`** |
| `32–96 px` | `11,116` | `7,634` | **`%68.7`** |
| `>96 px` | `1,068` | `932` | **`%87.3`** |

| Hata Kırılımı ve Boyut Recall | En Çok Nesne Kaçırılan Örnek (FN=216) |
| :---: | :---: |
| ![Hata Analizi](results/error_analysis.png) | ![En Kötü Örnek](results/missed_examples/01_fn216_0000295_02400_d_0000033.jpg) |

*(Sağdaki görselde Yeşil: TP, Mavi: kaçırılan FN, Kırmızı: FP.)*

---

## 5. Kutu Kayıpları (`IoU → GIoU → CIoU`) ve ONNX Dağıtım Kıyası

### Kutu Kaybı Evrimi (`src/box_losses.py`)
Ayrık kutularda `IoU` kaybı `1.0`'da sabitlenip gradyanı sıfırlarken `GIoU`/`CIoU` mesafeye göre yön verir; iç içe ama merkezi kayık veya farklı en-boy oranlı kutularda ise yalnızca `CIoU` farkı yakalar.

![Kutu Kayıpları](results/box_losses.png)

### PyTorch (`.pt`) vs ONNX (`.onnx`) CPU Kıyaslaması (`src/export_onnx.py`)

| Format | Boyut (MB) | CPU p50 (ms) | CPU p95 (ms) | Not |
| :--- | :---: | :---: | :---: | :--- |
| PyTorch (`.pt`) | `5.23` | `89.90` | `174.52` | FP16 ağırlık, Intel CPU'da oneDNN |
| ONNX (`.onnx`) | `10.18` | `149.76` | `254.40` | FP32 export (`CPUExecutionProvider`) |

![ONNX Benchmark](results/onnx_benchmark.png)

> **Not:** Ham `ONNXRuntime CPUExecutionProvider`, Intel CPU'da PyTorch'un oneDNN optimizasyonundan daha yavaştır. ONNX burada PyTorch bağımlılığını kaldırmak (`~15 MB` runtime / C++ uyumu) ve `OpenVINO` / `TensorRT` / `INT8 quantization` hedeflerine geçiş köprüsü olarak kullanılmıştır.

---

## 6. Proje Yapısı ve Çalıştırma

```text
p01_kucuk_nesne/
├─ configs/         # Deney YAML dosyaları (e005_baseline.yaml, e007_cls_weight.yaml)
├─ src/             # download_data, analyze_data, visdrone_to_yolo, make_manifest,
│                   # preprocess, check_preprocess, train, error_analysis, box_losses, export_onnx
├─ tests/           # pytest birim testleri (test_letterbox.py)
└─ results/         # Grafikler, experiments.csv, manifest, hata örnekleri
```

```powershell
# Kurulum ve testler
uv sync
uv run ruff check .
uv run pytest -q

# Veri hazırlığı ve analiz
uv run python -m src.download_data
uv run python -m src.analyze_data
uv run python -m src.visdrone_to_yolo
uv run python -m src.make_manifest

# Eğitim, hata analizi ve ONNX export
uv run python -m src.train --config configs/e005_baseline.yaml
uv run python -m src.error_analysis
uv run python -m src.export_onnx
```
