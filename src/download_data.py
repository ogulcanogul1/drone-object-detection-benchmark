"""VisDrone2019-DET ham veri setini proje içindeki data/VisDrone altına indirir."""

from pathlib import Path

from ultralytics.utils import ASSETS_URL
from ultralytics.utils.downloads import download

SPLITS = [
    "VisDrone2019-DET-train",
    "VisDrone2019-DET-val",
    "VisDrone2019-DET-test-dev",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "VisDrone"
    root.mkdir(parents=True, exist_ok=True)

    # Zaten indirilmiş split varsa tekrar indirme
    missing = [s for s in SPLITS if not (root / s).exists()]
    if not missing:
        print(f"Veri zaten hazır: {root}")
        return

    urls = [f"{ASSETS_URL}/{s}.zip" for s in missing]
    print(f"İndiriliyor ({len(urls)} dosya) -> {root}")
    download(urls, dir=root, threads=4)


if __name__ == "__main__":
    main()
