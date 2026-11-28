"""Sıfırdan görüntü ön işleme: letterbox, tensor dönüşümü ve kutu geri dönüşümü."""

import cv2
import numpy as np
import torch


def letterbox(
    img: np.ndarray,
    size: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """En-boy oranını koruyarak görüntüyü kare (size x size) yapar, boşluğu doldurur.

    Döndürür: (kare_görüntü, ölçek_oranı, (sol_dolgu_px, üst_dolgu_px)).
    """
    h, w = img.shape[:2]
    scale = min(size / h, size / w)  # Uzun kenarı size'a sığdıran ortak ölçek
    new_w = round(w * scale)
    new_h = round(h * scale)

    # Küçültmede aliasing'i azaltmak için INTER_AREA, büyütmede INTER_LINEAR seçilir
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)  # Boyutlandırır

    # Kalan boşluğu iki yana eşit dağıtır (±0.1 yuvarlama ile tam size piksel olur)
    dw = (size - new_w) / 2.0
    dh = (size - new_h) / 2.0
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)

    # Görüntü kenarlarına sabit gri (114, 114, 114) çerçeve ekler
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (left, top)


def to_tensor(img: np.ndarray, swap_rb: bool = True) -> torch.Tensor:
    """BGR (H, W, 3) uint8 görüntüyü modelin beklediği (1, 3, H, W) float32 tensöre çevirir.

    swap_rb=False verilirse bilerek BGR/RGB renk sırası hatası simüle edilir.
    """
    if swap_rb:
        # OpenCV BGR okur; PyTorch/YOLO modelleri RGB beklediği için kanalları çevirir
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    chw = img.transpose(2, 0, 1)  # Eksen sırasını (H, W, C) -> (C, H, W) yapar
    # Bellekte bitişik (contiguous) float32 diziye çevirip [0, 1] aralığına normalize eder
    arr = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # Batch ekseni ekler: (1, 3, H, W)


def unletterbox_boxes(
    boxes: np.ndarray,
    scale: float,
    pad: tuple[int, int],
) -> np.ndarray:
    """Letterbox (640x640) üzerindeki [x1, y1, x2, y2] kutularını orijinal görüntüye çevirir.

    Önce dolgu (pad) pikselini çıkarır, sonra ölçek oranına böler.
    """
    out = boxes.astype(np.float32).copy()
    if len(out) == 0:
        return out
    pad_x, pad_y = pad
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / scale  # x1, x2 geri dönüşümü
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / scale  # y1, y2 geri dönüşümü
    return out
