"""Klassik rasm operatsiyalari (normalizatsiya bosqichi uchun).

GPU shart emas — OpenCV/NumPy. Deep-edge'ga tozaroq kirish tayyorlaydi.
"""

from __future__ import annotations

import cv2
import numpy as np


def flat_field(gray: np.ndarray, sigma: int) -> np.ndarray:
    """Notekis yorug'lik/katta soyalarni olib tashlash: past-chastota foniga bo'lish.

    gray: uint8 (H,W) → uint8 (H,W).
    """
    g = gray.astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), sigma)
    bg[bg < 1] = 1
    norm = g / bg
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def deglare(img_bgr: np.ndarray, sat_thresh: int = 245, dilate: int = 3) -> np.ndarray:
    """Yaltirash/aks etish (to'yingan yorug' dog'lar)ni inpaint bilan olib tashlash.

    img_bgr: uint8 (H,W,3) → uint8 (H,W,3).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    highlight = (gray >= sat_thresh).astype(np.uint8) * 255
    if highlight.sum() == 0:
        return img_bgr
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
    highlight = cv2.dilate(highlight, k)
    return cv2.inpaint(img_bgr, highlight, 3, cv2.INPAINT_TELEA)


def guided_filter(src: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """O'zi-boshqaruvchi guided filter — chetni saqlab, mayda teksturani bostiradi.

    ximgproc'siz sof implementatsiya (box filter asosida).
    src: uint8 (H,W) → uint8 (H,W).
    """
    if radius <= 0:
        return src
    I = src.astype(np.float32) / 255.0
    p = I
    r = radius
    ksize = (2 * r + 1, 2 * r + 1)

    def box(x):
        return cv2.boxFilter(x, -1, ksize, normalize=True)

    mean_I = box(I)
    mean_p = box(p)
    corr_I = box(I * I)
    corr_Ip = box(I * p)
    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    q = box(a) * I + box(b)
    return np.clip(q * 255.0, 0, 255).astype(np.uint8)
