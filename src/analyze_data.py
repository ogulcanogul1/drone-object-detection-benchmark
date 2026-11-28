"""VisDrone2019-DET train etiketlerini analiz eder ve grafik/rapor üretir."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}


def load_annotations(ann_dir: Path) -> pd.DataFrame:
    """Tüm VisDrone .txt etiket dosyalarını tek bir DataFrame'e okur."""
    rows = []
    for txt_path in sorted(ann_dir.glob("*.txt")):
        image_id = txt_path.stem
        text = txt_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        for line in text.splitlines():
            parts = line.split(",")
            if len(parts) < 8:
                continue
            x, y, w, h, score, cat, trunc, occ = map(int, parts[:8])
            rows.append((image_id, x, y, w, h, score, cat, trunc, occ))

    cols = ["image_id", "x", "y", "w", "h", "score", "category", "truncation", "occlusion"]
    return pd.DataFrame(rows, columns=cols)


def plot_stats(valid: pd.DataFrame, per_img: pd.Series, out_path: Path) -> None:
    """4 panelli veri analizi grafiği çizer."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    # 1) Sınıf dağılımı
    cls_counts = valid["class_name"].value_counts().sort_values()
    axes[0, 0].barh(cls_counts.index, cls_counts.values, color="#2b6cb0")
    axes[0, 0].set_title("Sınıf Dağılımı (score != 0, 1..10)")
    axes[0, 0].set_xlabel("Nesne Sayısı")

    # 2) Nesne boyutu histogramı (log x)
    sizes = valid["size"].clip(lower=1.0)
    bins = np.logspace(np.log10(sizes.min()), np.log10(sizes.max()), 50)
    axes[0, 1].hist(sizes, bins=bins, color="#3182ce", edgecolor="white", linewidth=0.4)
    axes[0, 1].set_xscale("log")
    axes[0, 1].axvline(32, color="#e53e3e", linestyle="--", linewidth=1.5, label="32 px (COCO small)")
    axes[0, 1].axvline(16, color="#dd6b20", linestyle=":", linewidth=1.5, label="16 px (tiny)")
    axes[0, 1].set_title("Nesne Boyutu Dağılımı (sqrt(w*h), log eksen)")
    axes[0, 1].set_xlabel("Boyut (piksel)")
    axes[0, 1].set_ylabel("Frekans")
    axes[0, 1].legend()

    # 3) Görüntü başına nesne sayısı
    axes[1, 0].hist(per_img.values, bins=40, color="#38a169", edgecolor="white", linewidth=0.4)
    axes[1, 0].axvline(per_img.median(), color="#1a202c", linestyle="--", label=f"Medyan: {per_img.median():.0f}")
    axes[1, 0].set_title("Görüntü Başına Nesne Sayısı")
    axes[1, 0].set_xlabel("Nesne / Görüntü")
    axes[1, 0].set_ylabel("Görüntü Sayısı")
    axes[1, 0].legend()

    # 4) Sınıfa göre boyut kutu grafiği
    order = cls_counts.index.tolist()
    data_by_cls = [valid.loc[valid["class_name"] == c, "size"].clip(lower=1.0).values for c in order]
    axes[1, 1].boxplot(data_by_cls, tick_labels=order, orientation="horizontal", showfliers=False)
    axes[1, 1].set_xscale("log")
    axes[1, 1].axvline(32, color="#e53e3e", linestyle="--", linewidth=1.2, label="32 px")
    axes[1, 1].set_title("Sınıfa Göre Nesne Boyutu (uç değerler gizli)")
    axes[1, 1].set_xlabel("Boyut (piksel, log)")
    axes[1, 1].legend()

    fig.suptitle("VisDrone2019-DET Train Veri Analizi", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    ann_dir = project_root / "data" / "VisDrone" / "VisDrone2019-DET-train" / "annotations"
    df = load_annotations(ann_dir)

    n_images = len(list(ann_dir.glob("*.txt")))
    ignored_count = int((df["score"] == 0).sum())
    others_count = int(((df["score"] != 0) & (df["category"] == 11)).sum())

    # Geçerli ana sınıflar (score != 0 ve category 1..10)
    valid = df[(df["score"] != 0) & (df["category"].isin(CLASSES)) & (df["w"] > 0) & (df["h"] > 0)].copy()
    valid["class_name"] = valid["category"].map(CLASSES)
    valid["size"] = np.sqrt(valid["w"] * valid["h"])

    pct_lt_32 = float((valid["size"] < 32).mean() * 100)
    pct_lt_16 = float((valid["size"] < 16).mean() * 100)
    per_img = valid.groupby("image_id").size()

    results_dir = Path(__file__).resolve().parents[1] / "results"
    plot_stats(valid, per_img, results_dir / "data_stats.png")

    cls_summary = (
        valid.groupby("class_name")["size"]
        .agg(adet="count", medyan_px="median", lt32_pct=lambda s: (s < 32).mean() * 100)
        .sort_values("adet", ascending=False)
    )

    table_rows = [
        "| Sınıf | Adet | Medyan (px) | <32 px (%) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for cls_name, row in cls_summary.iterrows():
        table_rows.append(
            f"| {cls_name} | {int(row['adet']):,} | {row['medyan_px']:.1f} | %{row['lt32_pct']:.1f} |"
        )

    md_lines = [
        "# VisDrone2019-DET Train Veri Analizi",
        "",
        f"- Toplam görüntü: **{n_images}**",
        f"- Geçerli nesne (1..10 sınıf, `score != 0`): **{len(valid):,}**",
        f"- Ignored region (`score == 0`): **{ignored_count:,}**",
        f"- `others` (`category == 11`): **{others_count:,}**",
        f"- `32 px` altı (COCO small): **%{pct_lt_32:.1f}**",
        f"- `16 px` altı (tiny): **%{pct_lt_16:.1f}**",
        f"- Görüntü başına nesne: ort **{per_img.mean():.1f}**, medyan **{per_img.median():.0f}**, max **{per_img.max()}**",
        "",
        "## Sınıf Özeti",
        "",
        *table_rows,
        "",
    ]
    (results_dir / "data_stats.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Görüntü: {n_images} | Geçerli nesne: {len(valid):,} | Ignored: {ignored_count:,} | Others: {others_count:,}")
    print(f"< 32 px: %{pct_lt_32:.1f} | < 16 px: %{pct_lt_16:.1f}")
    print(f"Görüntü/nesne -> ort: {per_img.mean():.1f}, medyan: {per_img.median():.0f}, max: {per_img.max()}")
    print("\nSınıf özeti:")
    print(cls_summary.round(1))


if __name__ == "__main__":
    main()
