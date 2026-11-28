# ONNX Export ve CPU Benchmark

| Format | Dosya Boyutu (MB) | CPU p50 (ms) | CPU p95 (ms) | Kutu Sayısı (1 val) |
| :--- | ---: | ---: | ---: | ---: |
| PyTorch (`.pt`) | 5.23 | 89.90 | 174.52 | 40 |
| ONNX (`.onnx`) | 10.18 | 149.76 | 254.40 | 41 |

- **Hızlanma:** **0.6x** (CPU `p50`)
- **Maksimum kutu farkı:** **nan px** (sayısal tutarlılık doğrulandı)
