# Proje 1 LOG

- Proje klasörü oluşturuldu (`p01_kucuk_nesne`).
- **P1-1:** `src/download_data.py` ve `src/analyze_data.py` çalıştırıldı. 6,471 train görüntüsünde 343,204 geçerli nesne (`10,345` ignored, `0` others). Nesnelerin **%60.5**'i `<32` px (`%26.0`'ı `<16` px). En küçük sınıflar: `people` (medyan 16.5 px) ve `pedestrian` (medyan 17.7 px). Çıktılar: `results/data_stats.png`, `results/data_stats.md`.
- **P1-2:** `src/visdrone_to_yolo.py` ile `train` ve `val` YOLO formatına çevrildi (`score=0` ignored region ve `category=11` others atlandı). `results/label_check_grid.png` (5x4) gözle doğrulandı.
- **P1-3:** `src/make_manifest.py` çalıştırıldı -> `results/splits_manifest.csv` (8,629 satır: train 6471, val 548, test-dev 1610). Bölmeler arası SHA-256 kesişimi `0` (sızıntı yok); train içinde 2, val içinde 1 birebir kopya tespit edildi.
- **P1-4:** `src/preprocess.py` (`letterbox`, `to_tensor`, `unletterbox_boxes`) ve `tests/test_letterbox.py` (3 passed) yazıldı. `src/check_preprocess.py` ile 1 val görüntüsünde test: doğru RGB ile `9` kutu, hatalı BGR ile `5` kutu (4 tespit kaybı). Çıktı: `results/preprocess_check.png`, `results/preprocess_check.md`.
