"""
AI ArtCAM — "Photo cleanup / underlay" yadrosi (A variant).

Maqsad: o'yilgan eshik/mebel fotosidan avtomatik DXF chiqarish EMAS
(bu bunday fotolar uchun realistik emas), balki rasmni tozalab,
ArtCAM ustasiga **toza podложka (underlay)** berish — u ustidan
tezroq qo'lda chizadi. Maqsad: chizish vaqtini 2-3 barobar kamaytirish.

Texnikalar:
  - flat-field: notekis yorug'lik / katta soyalarni olib tashlash
  - CLAHE: mahalliy kontrastni oshirish (relief detalini chiqaradi)
  - unsharp: o'yiq chetlarini kuchaytirish
  - XDoG: qalam-chizma (line-art) ko'rinishi — chizish uchun eng qulay
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EnhanceParams:
    max_dim: int = 1600
    flat_sigma: int = 25        # flat-field fon bahosi (katta = yumshoqroq)
    clahe_clip: float = 2.5     # CLAHE kuchi
    clahe_tile: int = 8         # CLAHE katak o'lchami
    unsharp: float = 1.0        # chetlarni kuchaytirish (0 = o'chirilgan)
    denoise: int = 5            # bilateral kuchi (0 = o'chirilgan)
    # XDoG (line-art)
    xdog_sigma: float = 1.1
    xdog_k: float = 1.6         # ikkinchi gaussian nisbati
    xdog_p: float = 20.0        # o'tkirlik
    xdog_eps: float = 0.5       # ostona (0..1, tanh markazi)
    xdog_phi: float = 12.0      # o'tish keskinligi


def _read_gray(data: bytes, max_dim: int) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Rasmni o'qib bo'lmadi.")
    h, w = img.shape[:2]
    s = max_dim / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _flatfield(gray: np.ndarray, sigma: int) -> np.ndarray:
    """Notekis yorug'likni olib tashlash: rasmni past-chastota foniga bo'lish."""
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    bg[bg < 1] = 1
    norm = gray.astype(np.float32) / bg
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def _clahe(gray: np.ndarray, clip: float, tile: int) -> np.ndarray:
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return c.apply(gray)


def _unsharp(gray: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return gray
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)
    return sharp


def _xdog(gray: np.ndarray, p: EnhanceParams) -> np.ndarray:
    """XDoG — qalam-chizma / line-art ko'rinishi (chizish uchun podложka)."""
    g = gray.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), p.xdog_sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), p.xdog_sigma * p.xdog_k)
    # o'tkirlashtirilgan DoG
    dog = (1 + p.xdog_p) * g1 - p.xdog_p * g2
    # yumshoq ostona (tanh)
    eps = p.xdog_eps
    out = np.where(dog >= eps, 1.0, 1.0 + np.tanh(p.xdog_phi * (dog - eps)))
    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8)


def _png(gray: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", gray)
    return buf.tobytes() if ok else b""


def enhance(data: bytes, p: EnhanceParams) -> dict:
    """Bir necha 'underlay' variant qaytaradi (PNG bytes)."""
    gray = _read_gray(data, p.max_dim)

    if p.denoise > 0:
        gray = cv2.bilateralFilter(gray, d=p.denoise, sigmaColor=50, sigmaSpace=50)

    flat = _flatfield(gray, p.flat_sigma)
    clahe = _clahe(flat, p.clahe_clip, p.clahe_tile)
    sharp = _unsharp(clahe, p.unsharp)
    lineart = _xdog(sharp, p)

    h, w = gray.shape[:2]
    return {
        "flat": _png(flat),        # yorug'lik tekislangan
        "enhanced": _png(sharp),   # kontrast + chetlar kuchaytirilgan
        "lineart": _png(lineart),  # qalam-chizma (asosiy podложka)
        "size": (w, h),
    }
