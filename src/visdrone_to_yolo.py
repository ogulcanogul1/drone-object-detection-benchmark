"""VisDrone etiketlerini YOLO formatına çevirir ve 5x4 doğrulama ızgarası üretir."""

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from PIL import Image

SPLITS = ["train", "val"]


def convert_split(visdrone_root: Path, split: str) -> tuple[int, int, int]:
    """Bir split'teki tüm VisDrone .txt dosyalarını YOLO labels/ klasörüne çevirir."""
    split_dir = visdrone_root / f"VisDrone2019-DET-{split}"
    ann_dir = split_dir / "annotations"
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_files, n_boxes, n_skipped = 0, 0, 0
    txt_paths = sorted(ann_dir.glob("*.txt"))
    total = len(txt_paths)
    for i, txt_path in enumerate(txt_paths, start=1):
        if i % 1000 == 0 or i == total:
            print(f"  [{split}] {i}/{total} dosya işlendi...", flush=True)
        img_path = img_dir / f"{txt_path.stem}.jpg"
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        yolo_lines = []
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) < 8:
                continue
            x, y, w, h, score, cat = map(int, parts[:6])

            # score=0 (ignored), category=11 (others) veya geçersiz kutu atlanır
            if score == 0 or cat < 1 or cat > 10 or w <= 0 or h <= 0:
                n_skipped += 1
                continue

            cls_id = cat - 1
            # Piksel (sol-üst x, y, w, h) -> YOLO normalize merkez (cx, cy, nw, nh) [0, 1]
            cx = max(0.0, min(1.0, (x + w / 2.0) / img_w))
            cy = max(0.0, min(1.0, (y + h / 2.0) / img_h))
            nw = max(0.0, min(1.0, w / img_w))
            nh = max(0.0, min(1.0, h / img_h))
            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
            n_boxes += 1

        (lbl_dir / txt_path.name).write_text("".join(yolo_lines), encoding="utf-8")
        n_files += 1

    return n_files, n_boxes, n_skipped


def save_check_grid(visdrone_root: Path, out_path: Path, n_samples: int = 20, seed: int = 42) -> None:
    """Rastgele 20 train görüntüsünde YOLO kutularını (yeşil) ve ignored region'ları (kırmızı) çizer."""
    split_dir = visdrone_root / "VisDrone2019-DET-train"
    img_paths = sorted((split_dir / "images").glob("*.jpg"))
    rng = random.Random(seed)
    samples = rng.sample(img_paths, min(n_samples, len(img_paths)))

    fig, axes = plt.subplots(4, 5, figsize=(20, 14), dpi=120)
    for ax, img_path in zip(axes.flat, samples, strict=False):
        img = cv2.imread(str(img_path))  # Görüntüyü diskten BGR formatında (H, W, 3) okur
        img_h, img_w = img.shape[:2]

        # Ignored region (kırmızı) ham etiketten okunur
        raw_txt = split_dir / "annotations" / f"{img_path.stem}.txt"
        for line in raw_txt.read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 6 and int(parts[4]) == 0:
                x, y, w, h = map(int, parts[:4])
                # Görüntü üzerine (x, y) sol-üst, (x+w, y+h) sağ-alt köşe ile kırmızı (BGR: 0,0,255) dikdörtgen çizer
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Dönüştürülmüş YOLO kutuları (yeşil)
        lbl_txt = split_dir / "labels" / f"{img_path.stem}.txt"
        for line in lbl_txt.read_text(encoding="utf-8").splitlines():
            _, cx, cy, nw, nh = map(float, line.split())
            # Normalize YOLO merkez koordinatlarını tekrar piksel köşelerine (x1, y1, x2, y2) çevir
            x1 = int((cx - nw / 2) * img_w)
            y1 = int((cy - nh / 2) * img_h)
            x2 = int((cx + nw / 2) * img_w)
            y2 = int((cy + nh / 2) * img_h)
            # Yeşil (BGR: 0,255,0) ve 2 px kalınlıkta kutu çizer
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Matplotlib RGB beklediği için OpenCV'nin BGR renk sırasını RGB'ye çevirir
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(img_path.stem, fontsize=8)
        ax.axis("off")

    fig.suptitle("YOLO Dönüşüm Kontrolü (Yeşil: YOLO kutu, Kırmızı: Ignored)", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    visdrone_root = project_root / "data" / "VisDrone"

    for split in SPLITS:
        n_files, n_boxes, n_skipped = convert_split(visdrone_root, split)
        print(f"{split}: {n_files} dosya | {n_boxes:,} kutu yazıldı | {n_skipped:,} atlandı")

    grid_path = project_root / "results" / "label_check_grid.png"
    save_check_grid(visdrone_root, grid_path)
    print(f"Doğrulama ızgarası kaydedildi: {grid_path}")


if __name__ == "__main__":
    main()
