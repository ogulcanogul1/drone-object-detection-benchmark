"""VisDrone train/val/test-dev bölmeleri için SHA-256 manifesti üretir ve sızıntıyı kontrol eder."""

import csv
import hashlib
from pathlib import Path

SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test-dev": "VisDrone2019-DET-test-dev",
}


def sha256_file(path: Path) -> str:
    """Bir dosyanın içeriğinden benzersiz SHA-256 parmak izi (hash) üretir.

    Aynı görüntünün farklı isimle başka bir bölmede kopyalanıp kopyalanmadığını
    anlamak için dosya adı yerine içeriğin özetini çıkarır.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        # Dosyayı tek seferde RAM'e yüklemek yerine 64 KB'lık parçalar halinde okur
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)  # Her parçayı aynı hash hesabının devamına ekler
    return h.hexdigest()  # 64 karakterlik onaltılık (hex) özet metni döndürür


def check_split_overlaps(hashes_by_split: dict[str, set[str]]) -> dict[tuple[str, str], set[str]]:
    """Bölmeler (train/val/test-dev) arasında birebir kopya görüntü olup olmadığını kontrol eder.

    Her bölmenin SHA-256 kümesini diğer bölmelerle kesiştirir. Kesişim boş değilse
    aynı fotoğraf iki farklı bölmede de var demektir (veri sızıntısı / leakage).
    """
    overlaps: dict[tuple[str, str], set[str]] = {}
    split_names = list(hashes_by_split.keys())

    # Her bölme çiftini (ör. train-val, train-test, val-test) yalnızca bir kez kıyaslar
    for idx, a in enumerate(split_names):
        for b in split_names[idx + 1 :]:
            common = hashes_by_split[a] & hashes_by_split[b]  # Küme kesişimi: ortak hash'ler
            overlaps[(a, b)] = common
            print(f"Kesişim ({a} & {b}): {len(common)}")

    return overlaps


def main() -> None:
    """Tüm bölmelerdeki görüntüleri tarar, sızıntı kontrolü yapar ve CSV manifesti yazar."""
    project_root = Path(__file__).resolve().parents[1]
    visdrone_root = project_root / "data" / "VisDrone"
    out_csv = project_root / "results" / "splits_manifest.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)  # results/ klasörü yoksa oluşturur

    rows: list[tuple[str, str, str]] = []
    hashes_by_split: dict[str, set[str]] = {}

    for split_name, folder_name in SPLITS.items():
        img_dir = visdrone_root / folder_name / "images"
        img_paths = sorted(img_dir.glob("*.jpg"))  # Klasördeki tüm .jpg dosyalarını sıralı alır
        split_hashes: set[str] = set()

        for i, img_path in enumerate(img_paths, start=1):
            digest = sha256_file(img_path)
            rows.append((img_path.name, split_name, digest))
            split_hashes.add(digest)
            if i % 1000 == 0 or i == len(img_paths):
                print(f"  [{split_name}] {i}/{len(img_paths)} hash hesaplandı", flush=True)

        hashes_by_split[split_name] = split_hashes
        # Toplam sayı > benzersiz hash ise aynı bölmenin kendi içinde kopya görüntü vardır
        intra_dups = len(img_paths) - len(split_hashes)
        print(f"{split_name}: {len(img_paths)} görüntü ({len(split_hashes)} benzersiz, {intra_dups} iç kopya)")

    check_split_overlaps(hashes_by_split)

    # Tüm görüntü-bölme-hash kayıtlarını tek bir CSV dosyasına yazar ("w" eskisini sıfırlar)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dosya", "bolme", "sha256"])  # Başlık satırı
        writer.writerows(rows)  # Veri satırları

    print(f"Manifest kaydedildi: {out_csv} ({len(rows)} satır)")


if __name__ == "__main__":
    main()
