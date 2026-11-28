"""IoU, GIoU ve CIoU kutu kayıplarını 3 yapay kutu çifti üzerinde hesaplar ve görselleştirir."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches


def box_iou_giou_ciou(b1: np.ndarray, b2: np.ndarray) -> dict[str, float]:
    """İki [x1, y1, x2, y2] kutu için IoU, GIoU ve CIoU kayıplarını (1 - metrik) hesaplar."""
    x1_i, y1_i = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2_i, y2_i = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2_i - x1_i) * max(0.0, y2_i - y1_i)

    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    w2, h2 = b2[2] - b2[0], b2[3] - b2[1]
    union = max(w1 * h1 + w2 * h2 - inter, 1e-9)
    iou = inter / union

    # İki kutuyu da içine alan en küçük kapsayan kutu (enclosing box C)
    x1_c, y1_c = min(b1[0], b2[0]), min(b1[1], b2[1])
    x2_c, y2_c = max(b1[2], b2[2]), max(b1[3], b2[3])
    c_area = max((x2_c - x1_c) * (y2_c - y1_c), 1e-9)
    giou = iou - (c_area - union) / c_area

    # Merkezler arası Öklid mesafesinin karesi (rho^2) ve C'nin köşegen karesi (c^2)
    cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
    cx2, cy2 = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
    rho2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    c2 = max((x2_c - x1_c) ** 2 + (y2_c - y1_c) ** 2, 1e-9)

    # En-boy oranı farkı (aspect ratio consistency)
    v = (4.0 / (math.pi**2)) * (math.atan(w1 / max(h1, 1e-9)) - math.atan(w2 / max(h2, 1e-9))) ** 2
    alpha = v / max(1.0 - iou + v, 1e-9) if v > 0 else 0.0
    ciou = iou - (rho2 / c2) - alpha * v

    return {
        "iou_loss": round(1.0 - iou, 4),
        "giou_loss": round(1.0 - giou, 4),
        "ciou_loss": round(1.0 - ciou, 4),
    }


def main() -> None:
    """3 yapay senaryoda IoU/GIoU/CIoU kayıplarını karşılaştırır ve grafiğini kaydeder."""
    scenarios = [
        (
            "1) Ayrık Kutular\n(IoU=0 -> gradyan yok!)",
            np.array([0, 0, 10, 10], dtype=float),
            np.array([15, 15, 25, 25], dtype=float),
        ),
        (
            "2) İç İçe, Merkez Kayık\n(IoU & GIoU kör, CIoU ayırır)",
            np.array([0, 0, 20, 20], dtype=float),
            np.array([1, 1, 11, 11], dtype=float),
        ),
        (
            "3) Aynı Merkez, Farklı Oran\n(CIoU en-boy oranını cezalandırır)",
            np.array([0, 0, 20, 20], dtype=float),
            np.array([2, 8, 18, 12], dtype=float),
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=140)
    print(f"{'Senaryo':<34} | {'IoU_loss':>8} | {'GIoU_loss':>9} | {'CIoU_loss':>9}")
    print("-" * 68)

    for ax, (title, gt, pred) in zip(axes, scenarios, strict=False):
        res = box_iou_giou_ciou(gt, pred)
        short_name = title.splitlines()[0]
        print(f"{short_name:<34} | {res['iou_loss']:>8.4f} | {res['giou_loss']:>9.4f} | {res['ciou_loss']:>9.4f}")

        ax.add_patch(patches.Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, edgecolor="#38a169", linewidth=2.5, label="GT"))
        ax.add_patch(patches.Rectangle((pred[0], pred[1]), pred[2] - pred[0], pred[3] - pred[1], fill=False, edgecolor="#e53e3e", linewidth=2.5, linestyle="--", label="Tahmin"))
        ax.set_xlim(-2, 28)
        ax.set_ylim(-2, 28)
        ax.set_aspect("equal")
        ax.set_title(f"{title}\nIoU={res['iou_loss']:.3f} | GIoU={res['giou_loss']:.3f} | CIoU={res['ciou_loss']:.3f}", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)

    out_path = Path(__file__).resolve().parents[1] / "results" / "box_losses.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\nGrafik kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
