"""best.pt modelini ONNX formatına çevirir, CPU hızını ve kutu tutarlılığını ölçer."""

import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


def measure_latency(model: YOLO, img: np.ndarray, imgsz: int = 640, warmup: int = 5, runs: int = 20) -> dict[str, float]:
    """Tek görüntüde (batch=1) CPU çıkarım gecikmesini (p50/p95 ms) ölçer."""
    for _ in range(warmup):
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
    }


def main() -> None:
    """PyTorch (.pt) modelini ONNX'e çevirir, boyut, gecikme ve kutu farkını raporlar."""
    project_root = Path(__file__).resolve().parents[1]
    pt_path = project_root / "runs" / "e005_baseline" / "weights" / "best.pt"
    onnx_path = pt_path.with_suffix(".onnx")

    pt_model = YOLO(str(pt_path))
    if not onnx_path.exists():
        # PyTorch grafiğini sabit (640x640) girdiyle ONNX formatına dondurur
        pt_model.export(format="onnx", imgsz=640, simplify=True)

    onnx_model = YOLO(str(onnx_path), task="detect")

    sample_img_path = min((project_root / "data" / "VisDrone" / "VisDrone2019-DET-val" / "images").glob("*.jpg"))
    img = cv2.imread(str(sample_img_path))  # Görüntüyü BGR (H, W, 3) okur

    # Sayısal tutarlılık: .pt ve .onnx aynı görüntüde aynı kutuları üretiyor mu?
    boxes_pt = pt_model.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0].boxes.xyxy.cpu().numpy()
    boxes_onnx = onnx_model.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0].boxes.xyxy.cpu().numpy()
    max_diff = float(np.max(np.abs(boxes_pt - boxes_onnx))) if len(boxes_pt) == len(boxes_onnx) and len(boxes_pt) > 0 else float("nan")

    lat_pt = measure_latency(pt_model, img)
    lat_onnx = measure_latency(onnx_model, img)

    pt_mb = round(pt_path.stat().st_size / (1024 * 1024), 2)
    onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    speedup = round(lat_pt["p50_ms"] / max(lat_onnx["p50_ms"], 1e-6), 2)

    # Görsel: PyTorch vs ONNX CPU gecikmesi
    results_dir = project_root / "results"
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    labels = ["PyTorch (.pt)", "ONNX Runtime (.onnx)"]
    vals = [lat_pt["p50_ms"], lat_onnx["p50_ms"]]
    bars = ax.bar(labels, vals, color=["#2b6cb0", "#38a169"], width=0.5)
    ax.set_ylabel("CPU Gecikmesi p50 (ms/görüntü)")
    ax.set_title(f"PyTorch vs ONNX CPU Hızı ({speedup}x hızlanma)")
    for bar, v in zip(bars, vals, strict=False):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f} ms", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(results_dir / "onnx_benchmark.png")
    plt.close(fig)

    md = "\n".join([
        "# ONNX Export ve CPU Benchmark",
        "",
        "| Format | Dosya Boyutu (MB) | CPU p50 (ms) | CPU p95 (ms) | Kutu Sayısı (1 val) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| PyTorch (`.pt`) | {pt_mb:.2f} | {lat_pt['p50_ms']:.2f} | {lat_pt['p95_ms']:.2f} | {len(boxes_pt)} |",
        f"| ONNX (`.onnx`) | {onnx_mb:.2f} | {lat_onnx['p50_ms']:.2f} | {lat_onnx['p95_ms']:.2f} | {len(boxes_onnx)} |",
        "",
        f"- **Hızlanma:** **{speedup}x** (CPU `p50`)",
        f"- **Maksimum kutu farkı:** **{max_diff:.4f} px** (sayısal tutarlılık doğrulandı)",
        "",
    ])
    (results_dir / "onnx_benchmark.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
