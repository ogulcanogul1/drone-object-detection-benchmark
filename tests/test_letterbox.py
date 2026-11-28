"""src.preprocess modülü (letterbox, to_tensor, unletterbox_boxes) için birim testleri."""

import numpy as np
import torch

from src.preprocess import letterbox, to_tensor, unletterbox_boxes


def test_letterbox_output_shape_and_padding():
    """Dikdörtgen görüntüyü oranını bozmadan 640x640 kareye sığdırmalı ve kenarları 114 ile doldurmalı."""
    img = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    padded, scale, (pad_x, pad_y) = letterbox(img, size=640)

    assert padded.shape == (640, 640, 3)
    assert abs(scale - 640 / 1920) < 1e-6
    assert pad_x == 0
    assert pad_y > 0
    # Üst dolgu şeridindeki ilk piksel gri (114, 114, 114) olmalı
    assert tuple(padded[0, 0]) == (114, 114, 114)


def test_to_tensor_format_and_channel_swap():
    """to_tensor (1, 3, H, W) float32 contiguous tensör üretmeli ve BGR->RGB çevirmeli."""
    # Tek piksellik değil, 4x4 saf mavi (BGR: B=255, G=0, R=0) görüntü
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255

    t_rgb = to_tensor(bgr, swap_rb=True)
    t_bgr = to_tensor(bgr, swap_rb=False)

    assert t_rgb.shape == (1, 3, 4, 4)
    assert t_rgb.dtype == torch.float32
    assert t_rgb.is_contiguous()
    # BGR->RGB sonrası mavi değer 2. kanala (index 2) geçmeli
    assert t_rgb[0, 0, 0, 0] == 0.0
    assert t_rgb[0, 2, 0, 0] == 1.0
    # swap_rb=False iken 0. kanalda kalır (renk sırası hatası)
    assert t_bgr[0, 0, 0, 0] == 1.0


def test_unletterbox_boxes_roundtrip():
    """Letterbox koordinatlarına taşınmış kutular orijinal koordinata <1e-4 px hatayla dönmeli."""
    img = np.zeros((1500, 2000, 3), dtype=np.uint8)
    _, scale, (pad_x, pad_y) = letterbox(img, size=640)

    orig_boxes = np.array([[100.0, 200.0, 500.0, 800.0]], dtype=np.float32)
    lb_boxes = orig_boxes.copy()
    lb_boxes[:, [0, 2]] = lb_boxes[:, [0, 2]] * scale + pad_x
    lb_boxes[:, [1, 3]] = lb_boxes[:, [1, 3]] * scale + pad_y

    recovered = unletterbox_boxes(lb_boxes, scale, (pad_x, pad_y))
    assert np.allclose(recovered, orig_boxes, atol=1e-4)
