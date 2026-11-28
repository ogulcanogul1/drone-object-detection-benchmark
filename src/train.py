"""VisDrone YOLO eğitimini config'ten okuyup çalıştırır, benchmark ve grafikleri üretir."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

VISDRONE_CLASSES = {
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


def build_data_yaml(project_root: Path) -> Path:
    """Çalışma anında data/VisDrone için Ultralytics data.yaml dosyası üretir."""
    visdrone_dir = project_root / "data" / "VisDrone"
    yaml_path = visdrone_dir / "visdrone_yolo.yaml"
    data_cfg = {
        "path": str(visdrone_dir),
        "train": "VisDrone2019-DET-train/images",
        "val": "VisDrone2019-DET-val/images",
        "names": VISDRONE_CLASSES,
    }
    yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def measure_cpu_latency(model: YOLO, img_path: Path, imgsz: int, warmup: int = 3, runs: int = 15) -> dict:
    """Tek görüntüde (batch=1) CPU çıkarım gecikmesini (p50/p95 ms) ölçer."""
    img = cv2.imread(str(img_path))  # BGR (H, W, 3) okur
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


def plot_training_summary(run_dir: Path, results_dir: Path, exp_id: str, per_class_ap: dict[str, float]) -> None:
    """results.csv'den kayıp/mAP eğrilerini ve sınıf başına AP çubuk grafiğini çizer."""
    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
        for col, label in [
            ("train/box_loss", "box_loss"),
            ("train/cls_loss", "cls_loss"),
            ("train/dfl_loss", "dfl_loss"),
        ]:
            if col in df.columns:
                axes[0].plot(df["epoch"], df[col], marker="o", label=label)
        axes[0].set_title("Eğitim Kayıp Bileşenleri")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        for col, label in [
            ("metrics/mAP50(B)", "mAP50"),
            ("metrics/mAP50-95(B)", "mAP50-95"),
        ]:
            if col in df.columns:
                axes[1].plot(df["epoch"], df[col], marker="o", label=label)
        axes[1].set_title("Doğrulama mAP Eğrileri")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("mAP")
        axes[1].legend()

        fig.suptitle(f"{exp_id} — Eğitim Özeti", fontweight="bold")
        fig.tight_layout()
        results_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(results_dir / f"{exp_id}_curves.png")
        plt.close(fig)

    # Sınıf başına AP50-95 yatay çubuk grafiği
    items = sorted(per_class_ap.items(), key=lambda x: x[1])
    names, vals = zip(*items, strict=False)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.barh(names, vals, color="#2b6cb0")
    ax.set_title(f"{exp_id} — Sınıf Başına AP50-95")
    ax.set_xlabel("AP50-95")
    fig.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / f"{exp_id}_class_ap.png")
    plt.close(fig)


def save_results(
    project_root: Path,
    exp_id: str,
    cfg: dict,
    metrics: dict,
    duration_min: float,
) -> None:
    """Koşu metriklerini runs/<exp_id>/metrics.json ve results/experiments.csv'ye yazar."""
    run_dir = project_root / "runs" / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    exp_csv = project_root / "results" / "experiments.csv"
    exp_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not exp_csv.exists()
    with exp_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                ["exp_id", "model", "imgsz", "epochs", "mAP50_95", "mAP50", "cpu_p50_ms", "sure_dk"]
            )
        writer.writerow([
            exp_id,
            cfg["model"],
            metrics["imgsz"],
            metrics["epochs"],
            round(metrics["mAP50_95"], 4),
            round(metrics["mAP50"], 4),
            metrics["cpu_p50_ms"],
            round(duration_min, 2),
        ])


def main() -> None:
    """Config dosyasını okur, eğitimi başlatır, doğrulama + benchmark + grafikleri üretir."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config yolu")
    parser.add_argument("--smoke", action="store_true", help="CPU'da 1 epoch hızlı duman testi")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((project_root / args.config).read_text(encoding="utf-8"))
    data_yaml = build_data_yaml(project_root)

    exp_id = f"{cfg['exp_id']}_smoke" if args.smoke else cfg["exp_id"]
    device = "cpu" if args.smoke or not torch.cuda.is_available() else 0
    epochs = 1 if args.smoke else cfg["epochs"]
    imgsz = 320 if args.smoke else cfg["imgsz"]
    workers = 0 if device == "cpu" else cfg["workers"]
    fraction = 0.01 if args.smoke else cfg.get("fraction", 1.0)  # Duman testinde yalnız %1 veri kullanılır

    local_w = project_root / "weights" / cfg["model"]
    model_path = str(local_w) if local_w.exists() else cfg["model"]

    t0 = time.perf_counter()
    model = YOLO(model_path)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=cfg.get("patience", 5),        # Erken durdurma (early stopping)
        save_period=cfg.get("save_period", 5),  # Periyodik checkpoint kaydı
        imgsz=imgsz,
        batch=cfg["batch"],
        seed=cfg["seed"],
        amp=False if device == "cpu" else cfg["amp"],
        cls=cfg.get("cls", 0.5),                # Sınıf kayıp ağırlığı (varsayılan 0.5)
        workers=workers,
        fraction=fraction,
        device=device,
        project=str(project_root / "runs"),
        name=exp_id,
        exist_ok=True,
    )
    duration_min = (time.perf_counter() - t0) / 60.0

    val_res = model.val(data=str(data_yaml), imgsz=imgsz, device=device, workers=workers)
    per_class_ap = {
        VISDRONE_CLASSES[i]: round(float(ap), 4) for i, ap in enumerate(val_res.box.maps)
    }

    sample_img = min((project_root / "data" / "VisDrone" / "VisDrone2019-DET-val" / "images").glob("*.jpg"))
    lat = measure_cpu_latency(model, sample_img, imgsz=imgsz)

    metrics = {
        "exp_id": exp_id,
        "imgsz": imgsz,
        "epochs": epochs,
        "device": str(device),
        "mAP50_95": float(val_res.box.map),
        "mAP50": float(val_res.box.map50),
        "cpu_p50_ms": lat["p50_ms"],
        "cpu_p95_ms": lat["p95_ms"],
        "per_class_ap50_95": per_class_ap,
        "duration_min": round(duration_min, 2),
    }

    run_dir = project_root / "runs" / exp_id
    training_results_dir = project_root / "results" / "training"
    save_results(project_root, exp_id, cfg, metrics, duration_min)
    plot_training_summary(run_dir, training_results_dir, exp_id, per_class_ap)

    print(
        f"Tamamlandı: {exp_id} | süre={duration_min:.2f} dk | "
        f"mAP50-95={metrics['mAP50_95']:.4f} | mAP50={metrics['mAP50']:.4f} | "
        f"CPU p50={lat['p50_ms']} ms"
    )


if __name__ == "__main__":
    main()
