# Proje 1 — Küçük Nesne Tespiti ve Hata Analizi (VisDrone2019-DET)

## İddia
Küçük nesne tespitinde hata kaynakları ölçülerek ayrılır ve her iyileştirmenin (`imgsz`, `P2`, `SAHI`, augmentation, eşik) kazancı ile hız maliyeti tek tabloda gösterilir.

## Deney Tablosu

| exp_id | Değişen | mAP50-95 | mAP50 | AP_small | ms/görüntü (CPU) | Not |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `e005_baseline` | `yolo11n`, `imgsz=640`, 30 ep | `0.1635` | `0.2909` | — | `102.95` | Colab GPU, `70.55 dk` |
