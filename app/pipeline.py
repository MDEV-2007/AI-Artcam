"""
AI ArtCAM — rasmni tozalab, konturlarni ajratib, SVG va DXF chiqaradigan yadro.

Bosqichlar:
  1. Rasmni yuklash va o'lchamini cheklash
  2. Kul rang + shovqinni tozalash (bilateral filter)
  3. Binar maska (adaptiv threshold yoki Canny qirralar)
  4. Morfologik tozalash (bo'shliqlarni ulash, mayda dog'larni olib tashlash)
  5. Konturlarni topish va soddalashtirish
  6. SVG (ko'rish uchun) + DXF (ArtCAM uchun) chiqarish

Bu — yarim-avtomatik yondashuv: foydalanuvchi parametrlarni sozlab,
natijani darhol ko'radi. To'liq avtomatika emas — real, ishlaydigan model.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import ezdxf
import numpy as np


@dataclass
class Params:
    """Pipeline sozlamalari (web'dagi 'knob'lar)."""

    max_dim: int = 1400          # rasmning eng katta tomoni (px) — tezlik uchun
    method: str = "threshold"    # "threshold" | "edges"
    block_size: int = 25         # adaptiv threshold oynasi (toq son)
    c_value: int = 10            # adaptiv threshold ofseti
    canny_low: int = 50          # Canny past chegara
    canny_high: int = 150        # Canny yuqori chegara
    invert: bool = False         # naqsh oq fonda qora bo'lsa — False
    close_gaps: int = 3          # bo'shliqlarni ulash yadrosi (0 = o'chirilgan)
    min_area: int = 40           # bundan kichik konturlar tashlanadi (px^2)
    simplify: float = 1.5        # kontur soddalashtirish (approxPolyDP, px)
    target_width_mm: float = 0.0  # 0 dan katta bo'lsa — DXF shu enga masshtablanadi


@dataclass
class Result:
    binary_png: bytes            # tozalangan binar maska (PNG) — oldindan ko'rish
    svg: str                     # brauzerda ko'rish uchun
    dxf: bytes                   # ArtCAM uchun
    stats: dict = field(default_factory=dict)


def _read_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Rasmni o'qib bo'lmadi (format qo'llab-quvvatlanmaydi).")
    return img


def _resize(img: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img


def _binary_mask(img: np.ndarray, p: Params) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    if p.method == "edges":
        mask = cv2.Canny(gray, p.canny_low, p.canny_high)
    else:
        block = p.block_size if p.block_size % 2 == 1 else p.block_size + 1
        block = max(3, block)
        mask = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block, p.c_value,
        )

    if p.invert:
        mask = cv2.bitwise_not(mask)

    # Bo'shliqlarni ulash (uzilgan chiziqlarni birlashtirish)
    if p.close_gaps > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (p.close_gaps * 2 + 1, p.close_gaps * 2 + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    return mask


def _contours(mask: np.ndarray, p: Params) -> list[np.ndarray]:
    found, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[np.ndarray] = []
    for c in found:
        if cv2.contourArea(c) < p.min_area:
            continue
        if p.simplify > 0:
            c = cv2.approxPolyDP(c, p.simplify, True)
        if len(c) >= 2:
            out.append(c.reshape(-1, 2))
    return out


def _to_svg(contours: list[np.ndarray], w: int, h: int) -> str:
    paths = []
    for c in contours:
        d = "M " + " L ".join(f"{x} {y}" for x, y in c) + " Z"
        paths.append(f'<path d="{d}" />')
    body = "\n".join(paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n'
        f'<rect width="{w}" height="{h}" fill="white"/>\n'
        f'<g fill="none" stroke="black" stroke-width="1.2" '
        f'stroke-linejoin="round" stroke-linecap="round">\n{body}\n</g>\n</svg>'
    )


def _to_dxf(contours: list[np.ndarray], w: int, h: int, scale: float) -> bytes:
    """Konturlarni DXF LWPOLYLINE sifatida yozadi.

    DXF Y o'qi yuqoriga qaraydi, shu bois Y ni ag'daramiz (ko'zgu bo'lmasligi uchun).
    scale — px dan mm ga (0'dan katta target_width_mm berilganda).
    """
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    doc.layers.add("PATTERN", color=7)

    for c in contours:
        pts = [(float(x) * scale, float(h - y) * scale) for x, y in c]
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "PATTERN"})

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def process(image_bytes: bytes, p: Params) -> Result:
    img = _read_image(image_bytes)
    img = _resize(img, p.max_dim)
    h, w = img.shape[:2]

    mask = _binary_mask(img, p)
    contours = _contours(mask, p)

    scale = 1.0
    if p.target_width_mm and p.target_width_mm > 0:
        scale = p.target_width_mm / w

    svg = _to_svg(contours, w, h)
    dxf = _to_dxf(contours, w, h, scale)

    ok, buf = cv2.imencode(".png", mask)
    binary_png = buf.tobytes() if ok else b""

    total_pts = int(sum(len(c) for c in contours))
    stats = {
        "width_px": w,
        "height_px": h,
        "contours": len(contours),
        "points": total_pts,
        "scale_mm_per_px": round(scale, 5),
    }
    return Result(binary_png=binary_png, svg=svg, dxf=dxf, stats=stats)
