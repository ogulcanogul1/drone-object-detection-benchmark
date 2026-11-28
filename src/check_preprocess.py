"""Kendi ön işlememizi Ultralytics ile kıyaslar ve BGR/RGB hatasının etkisini ölçer."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from src.preprocess import letterbox, to_tensor, unletterbox_boxes


def main() -> None:
    """1 val görüntüsünde kutu farkını (<1 px) ve BGR/RGB renk sırası hatasını ölçer."""
    project_root = Path(__file__).resolve().parents[1]
    val_imgs = sorted((project_root / "data" / "VisDrone" / "VisDrone2019-DET-val" / "images").glob("*.jpg"))
    img_path = val_imgs[0]
    img = cv2.imread(str(img_path))  # BGR (H, W, 3) okur

    model = YOLO(str(project_root / "weights" / "yolo11n.pt"))

    # (a) Ultralytics'in kendi ön işlemesi (rect=False ile kare 640x640 zorlanır)
    res_ultra = model.predict(img, imgsz=640, rect=False, conf=0.25, verbose=False)[0]
    boxes_ultra = res_ultra.boxes.xyxy.cpu().numpy()

    # (b) Bizim ön işlememiz: letterbox + RGB tensor + unletterbox_boxes
    padded, scale, pad = letterbox(img, size=640)
    t_rgb = to_tensor(padded, swap_rb=True)
    res_ours = model.predict(t_rgb, imgsz=640, conf=0.25, verbose=False)[0]
    boxes_ours = unletterbox_boxes(res_ours.boxes.xyxy.cpu().numpy(), scale, pad)

    # (c) Bilerek renk sırası hatası: swap_rb=False (BGR verilir)
    t_bgr = to_tensor(padded, swap_rb=False)
    res_bgr = model.predict(t_bgr, imgsz=640, conf=0.25, verbose=False)[0]
    boxes_bgr = unletterbox_boxes(res_bgr.boxes.xyxy.cpu().numpy(), scale, pad)

    max_diff = float(np.max(np.abs(boxes_ultra - boxes_ours))) if len(boxes_ultra) == len(boxes_ours) and len(boxes_ultra) > 0 else float("nan")

    # Görselleştirme: doğru (RGB) vs hatalı (BGR)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=140)
    vis_ok = img.copy()
    for x1, y1, x2, y2 in boxes_ours.astype(int):
        cv2.rectangle(vis_ok, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Yeşil: doğru RGB
    axes[0].imshow(cv2.cvtColor(vis_ok, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Doğru RGB ({len(boxes_ours)} kutu, fark={max_diff:.3f} px)")
    axes[0].axis("off")

    vis_err = img.copy()
    for x1, y1, x2, y2 in boxes_bgr.astype(int):
        cv2.rectangle(vis_err, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Kırmızı: ters BGR
    axes[1].imshow(cv2.cvtColor(vis_err, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Hatalı BGR ({len(boxes_bgr)} kutu)")
    axes[1].axis("off")

    out_dir = project_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / "preprocess_check.png")
    plt.close(fig)

    md = "\n".join([
        "# Ön İşleme Doğrulama (P1-4)",
        "",
        f"- Test görüntüsü: `{img_path.name}` ({img.shape[1]}x{img.shape[0]})",
        f"- Ultralytics kutu sayısı: **{len(boxes_ultra)}**",
        f"- Bizim ön işleme kutu sayısı: **{len(boxes_ours)}**",
        f"- Maksimum piksel farkı: **{max_diff:.4f} px** (hedef `< 1.0 px`)",
        f"- Bilerek BGR ters verildiğinde kutu sayısı: **{len(boxes_bgr)}**",
        "",
    ])
    (out_dir / "preprocess_check.md").write_text(md, encoding="utf-8")

    print(f"Ultralytics: {len(boxes_ultra)} kutu | Bizim: {len(boxes_ours)} kutu | Max fark: {max_diff:.4f} px")
    print(f"BGR (hatalı): {len(boxes_bgr)} kutu")


if __name__ == "__main__":
    main()
