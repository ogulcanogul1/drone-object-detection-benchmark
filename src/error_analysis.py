"""e005_baseline modelinin val seti üzerindeki hatalarını sınıflandırır ve görselleştirir."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

CLASSES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

SIZE_BINS = [
    ("<16 px", 0.0, 16.0),
    ("16-32 px", 16.0, 32.0),
    ("32-96 px", 32.0, 96.0),
    (">96 px", 96.0, float("inf")),
]


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """İki [x1, y1, x2, y2] kutu kümesi arasındaki tüm çiftlerin IoU matrisini hesaplar.

    boxes_a: (N, 4), boxes_b: (M, 4) -> çıktı: (N, M) matris.
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    # Kesişim dikdörtgeninin köşeleri
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    return inter / union


def inside_ignored(pred_box: np.ndarray, ignored_boxes: np.ndarray, thresh: float = 0.5) -> bool:
    """Bir tahmin kutusunun alanının en az %50'si ignored region içindeyse True döndürür."""
    if len(ignored_boxes) == 0:
        return False
    x1 = np.maximum(pred_box[0], ignored_boxes[:, 0])
    y1 = np.maximum(pred_box[1], ignored_boxes[:, 1])
    x2 = np.minimum(pred_box[2], ignored_boxes[:, 2])
    y2 = np.minimum(pred_box[3], ignored_boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    pred_area = max((pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]), 1e-6)
    return bool(np.max(inter / pred_area) >= thresh)


def load_visdrone_gt(txt_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ham VisDrone etiketinden geçerli GT kutularını [x1,y1,x2,y2], sınıflarını ve ignored kutuları okur."""
    gt_boxes, gt_cls, ignored_boxes = [], [], []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(",")
        if len(parts) < 6:
            continue
        x, y, w, h, score, cat = map(int, parts[:6])
        if w <= 0 or h <= 0:
            continue
        box = [float(x), float(y), float(x + w), float(y + h)]
        if score == 0:
            ignored_boxes.append(box)
        elif 1 <= cat <= 10:
            gt_boxes.append(box)
            gt_cls.append(cat - 1)

    return (
        np.array(gt_boxes, dtype=np.float32).reshape(-1, 4),
        np.array(gt_cls, dtype=np.int64),
        np.array(ignored_boxes, dtype=np.float32).reshape(-1, 4),
    )


def save_missed_panel(samples: list[tuple[int, Path, np.ndarray, np.ndarray, np.ndarray]], out_dir: Path) -> None:
    """En çok nesne kaçırılan 10 val görüntüsünü (Yeşil: TP, Mavi: FN, Kırmızı: FP) kaydeder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # En yüksek FN sayısına göre sıralayıp ilk 10'u alır
    top10 = sorted(samples, key=lambda x: x[0], reverse=True)[:10]
    for rank, (fn_cnt, img_path, tp_boxes, fn_boxes, fp_boxes) in enumerate(top10, start=1):
        img = cv2.imread(str(img_path))  # Görüntüyü BGR (H, W, 3) okur
        for x1, y1, x2, y2 in tp_boxes.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)   # Yeşil: TP
        for x1, y1, x2, y2 in fp_boxes.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)   # Kırmızı: FP
        for x1, y1, x2, y2 in fn_boxes.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 100, 0), 2) # Mavi: FN (kaçırılan)
        cv2.imwrite(str(out_dir / f"{rank:02d}_fn{fn_cnt}_{img_path.stem}.jpg"), img)


def main() -> None:
    """val setinde tahmin alır, hata türlerini ve boyuta göre recall'u hesaplayıp raporlar."""
    project_root = Path(__file__).resolve().parents[1]
    val_dir = project_root / "data" / "VisDrone" / "VisDrone2019-DET-val"
    img_paths = sorted((val_dir / "images").glob("*.jpg"))
    model = YOLO(str(project_root / "runs" / "e005_baseline" / "weights" / "best.pt"))

    counts = {"tp": 0, "fn": 0, "fp_cls": 0, "fp_loc": 0, "fp_bg": 0, "ignored_pred": 0}
    size_stats = {name: {"tp": 0, "total": 0} for name, _, _ in SIZE_BINS}
    worst_samples = []

    for i, img_path in enumerate(img_paths, start=1):
        if i % 100 == 0 or i == len(img_paths):
            print(f"  [val analiz] {i}/{len(img_paths)} görüntü işlendi...", flush=True)

        gt_boxes, gt_cls, ignored = load_visdrone_gt(val_dir / "annotations" / f"{img_path.stem}.txt")
        res = model.predict(str(img_path), imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy()
        pred_cls = res.boxes.cls.cpu().numpy().astype(int)
        pred_conf = res.boxes.conf.cpu().numpy()

        # Güven skoruna göre azalan sırayla 1-1 açgözlü (greedy) eşleştirme
        order = np.argsort(-pred_conf)
        pred_boxes, pred_cls = pred_boxes[order], pred_cls[order]

        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
        matched_gt: set[int] = set()
        tp_mask = np.zeros(len(pred_boxes), dtype=bool)
        fp_mask = np.zeros(len(pred_boxes), dtype=bool)

        for p_idx in range(len(pred_boxes)):
            if len(gt_boxes) == 0:
                if inside_ignored(pred_boxes[p_idx], ignored):
                    counts["ignored_pred"] += 1
                else:
                    counts["fp_bg"] += 1
                    fp_mask[p_idx] = True
                continue

            ious = iou_mat[p_idx]
            best_gt = int(np.argmax(ious))
            best_iou = float(ious[best_gt])

            if best_iou >= 0.5 and pred_cls[p_idx] == gt_cls[best_gt] and best_gt not in matched_gt:
                matched_gt.add(best_gt)
                tp_mask[p_idx] = True
                counts["tp"] += 1
            elif inside_ignored(pred_boxes[p_idx], ignored):
                counts["ignored_pred"] += 1
            elif best_iou >= 0.5 and pred_cls[p_idx] != gt_cls[best_gt]:
                counts["fp_cls"] += 1
                fp_mask[p_idx] = True
            elif 0.1 < best_iou < 0.5:
                counts["fp_loc"] += 1
                fp_mask[p_idx] = True
            else:
                counts["fp_bg"] += 1
                fp_mask[p_idx] = True

        fn_mask = np.array([g not in matched_gt for g in range(len(gt_boxes))], dtype=bool)
        counts["fn"] += int(fn_mask.sum())

        # GT nesne boyutuna göre recall istatistiği
        if len(gt_boxes) > 0:
            ws = gt_boxes[:, 2] - gt_boxes[:, 0]
            hs = gt_boxes[:, 3] - gt_boxes[:, 1]
            sizes = np.sqrt(ws * hs)
            for g_idx, sz in enumerate(sizes):
                for b_name, lo, hi in SIZE_BINS:
                    if lo <= sz < hi:
                        size_stats[b_name]["total"] += 1
                        if g_idx in matched_gt:
                            size_stats[b_name]["tp"] += 1
                        break

        worst_samples.append((int(fn_mask.sum()), img_path, pred_boxes[tp_mask], gt_boxes[fn_mask], pred_boxes[fp_mask]))

    results_dir = project_root / "results"
    save_missed_panel(worst_samples, results_dir / "missed_examples")

    # Boyut grubu recall ve FN oranları
    fn_small = (size_stats["<16 px"]["total"] - size_stats["<16 px"]["tp"]) + (
        size_stats["16-32 px"]["total"] - size_stats["16-32 px"]["tp"]
    )
    fn_small_pct = 100.0 * fn_small / max(counts["fn"], 1)

    # Grafik: (1) Hata kırılımı (2) Boyuta göre recall
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    err_labels = ["TP", "FN (Kaçırılan)", "FP Konum", "FP Arka Plan", "FP Sınıf"]
    err_vals = [counts["tp"], counts["fn"], counts["fp_loc"], counts["fp_bg"], counts["fp_cls"]]
    axes[0].bar(err_labels, err_vals, color=["#38a169", "#3182ce", "#dd6b20", "#e53e3e", "#805ad5"])
    axes[0].set_title("Val Hata Kırılımı (conf=0.25, IoU=0.5)")
    axes[0].set_ylabel("Kutu Sayısı")
    axes[0].tick_params(axis="x", rotation=15)

    bin_names = [b[0] for b in SIZE_BINS]
    recalls = [100.0 * size_stats[n]["tp"] / max(size_stats[n]["total"], 1) for n in bin_names]
    axes[1].plot(bin_names, recalls, marker="o", linewidth=2, color="#2b6cb0")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Nesne Boyutuna Göre Recall (%)")
    axes[1].set_ylabel("Recall (%)")
    for x_i, r in enumerate(recalls):
        axes[1].annotate(f"%{r:.1f}", (x_i, r), textcoords="offset points", xytext=(0, 8), ha="center")

    fig.tight_layout()
    fig.savefig(results_dir / "error_analysis.png")
    plt.close(fig)

    md_lines = [
        "# P1-6 Hata Analizi (`e005_baseline`, val seti)",
        "",
        f"- **TP:** {counts['tp']:,} | **FN (Kaçırılan):** {counts['fn']:,}",
        f"- **FP Kırılımı:** Konum={counts['fp_loc']:,}, Arka plan={counts['fp_bg']:,}, Sınıf={counts['fp_cls']:,} (Ignored içi sayılmayan: {counts['ignored_pred']:,})",
        f"- **Kritik Bulgu:** Kaçırılan tüm nesnelerin **%{fn_small_pct:.1f}**'i `< 32 px` (küçük nesne)!",
        "",
        "## Boyuta Göre Recall",
        "",
        "| Boyut | Toplam GT | Yakalanan (TP) | Recall (%) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for b_name, _, _ in SIZE_BINS:
        tot = size_stats[b_name]["total"]
        tp = size_stats[b_name]["tp"]
        rec = 100.0 * tp / max(tot, 1)
        md_lines.append(f"| {b_name} | {tot:,} | {tp:,} | %{rec:.1f} |")

    (results_dir / "error_breakdown.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
