"""
AI ArtCAM — centerline (markaziy chiziq) vektorlash.

Muammo: findContours har chiziqning IKKALA chetini oladi (ikki tomonlama).
Yechim: chiziqlarni 1px markaziy chiziqqa yupqalab (skeletonize), keyin
skeletni poliliniyalarga aylantirish → har naqsh chizig'i BITTA toza chiziq.

Zanjir: foto → tozalash (enhance) → toza binar → skelet → poliliniyalar → SVG/DXF
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import ezdxf
import numpy as np
from skimage.morphology import skeletonize

from .enhance import EnhanceParams, enhance


@dataclass
class CenterlineParams:
    # tozalash (enhance) sozlamalari qayta ishlatiladi
    enhance: EnhanceParams = None
    # binar maska
    block_size: int = 21         # adaptiv threshold oynasi
    c_value: int = 6
    open_size: int = 1           # mayda dog'larni olib tashlash (morph open)
    close_gaps: int = 2          # uzilgan chiziqlarni ulash (morph close)
    min_branch: int = 12         # bundan qisqa skelet shoxlari tashlanadi (px)
    simplify: float = 1.5        # poliliniya soddalashtirish (px)
    target_width_mm: float = 0.0

    def __post_init__(self):
        if self.enhance is None:
            self.enhance = EnhanceParams()


@dataclass
class CenterlineResult:
    svg: str
    dxf: bytes
    skeleton_png: bytes
    stats: dict


# 8-qo'shni ofsetlar
_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _binary_from_photo(data: bytes, p: CenterlineParams) -> tuple[np.ndarray, int, int]:
    """Fotodan toza binar maska: enhance (line-art) -> threshold -> morfologiya."""
    en = enhance(data, p.enhance)
    arr = np.frombuffer(en["lineart"], np.uint8)
    lineart = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)  # oq fon, qora chiziq
    h, w = lineart.shape[:2]

    block = p.block_size if p.block_size % 2 == 1 else p.block_size + 1
    mask = cv2.adaptiveThreshold(
        lineart, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, max(3, block), p.c_value)

    if p.open_size > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (p.open_size * 2 + 1, p.open_size * 2 + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if p.close_gaps > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (p.close_gaps * 2 + 1, p.close_gaps * 2 + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask, w, h


def _neighbors(skel: np.ndarray, y: int, x: int):
    h, w = skel.shape
    for dy, dx in _NB:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
            yield ny, nx


def _trace_skeleton(skel: np.ndarray, min_branch: int) -> list[np.ndarray]:
    """Skeletni poliliniyalarga aylantiradi (tugun-tugun yurib)."""
    skel = skel.astype(bool)
    # har piksel qo'shnilar soni
    nb_count = np.zeros(skel.shape, np.uint8)
    ys, xs = np.nonzero(skel)
    for y, x in zip(ys, xs):
        nb_count[y, x] = sum(1 for _ in _neighbors(skel, y, x))

    visited_edge = np.zeros(skel.shape, bool)  # yurilgan piksellar
    polylines: list[np.ndarray] = []

    # tugunlar: uchlar (nc==1) yoki chorrahalar (nc>=3)
    node_mask = skel & ((nb_count == 1) | (nb_count >= 3))
    node_ys, node_xs = np.nonzero(node_mask)

    def walk(sy, sx, ny, nx):
        """Tugundan boshlab, daraja-2 piksellar bo'ylab keyingi tugungacha yuradi."""
        path = [(sy, sx), (ny, nx)]
        visited_edge[ny, nx] = True
        py, px = sy, sx
        cy, cx = ny, nx
        while nb_count[cy, cx] == 2:
            nxt = None
            for wy, wx in _neighbors(skel, cy, cx):
                if (wy, wx) != (py, px) and not visited_edge[wy, wx]:
                    nxt = (wy, wx)
                    break
            if nxt is None:
                break
            py, px = cy, cx
            cy, cx = nxt
            visited_edge[cy, cx] = True
            path.append((cy, cx))
        return path

    for y, x in zip(node_ys, node_xs):
        for ny, nx in _neighbors(skel, y, x):
            if not visited_edge[ny, nx]:
                path = walk(y, x, ny, nx)
                if len(path) >= min_branch or nb_count[y, x] == 1:
                    if len(path) >= 2:
                        polylines.append(np.array([(px, py) for py, px in path]))

    # yopiq halqalar (tugunsiz) — qolgan yurilmagan piksellar
    remaining = skel & ~visited_edge
    ys2, xs2 = np.nonzero(remaining)
    for y, x in zip(ys2, xs2):
        if visited_edge[y, x] or nb_count[y, x] == 0:
            continue
        # halqani ergashib yuramiz
        loop = [(y, x)]
        visited_edge[y, x] = True
        cy, cx = y, x
        py, px = -1, -1
        while True:
            nxt = None
            for wy, wx in _neighbors(skel, cy, cx):
                if (wy, wx) != (py, px) and not visited_edge[wy, wx]:
                    nxt = (wy, wx)
                    break
            if nxt is None:
                break
            py, px = cy, cx
            cy, cx = nxt
            visited_edge[cy, cx] = True
            loop.append((cy, cx))
        if len(loop) >= min_branch:
            polylines.append(np.array([(px, py) for py, px in loop]))

    return polylines


def _simplify(polylines: list[np.ndarray], eps: float) -> list[np.ndarray]:
    if eps <= 0:
        return polylines
    out = []
    for pl in polylines:
        approx = cv2.approxPolyDP(pl.reshape(-1, 1, 2).astype(np.int32), eps, False)
        out.append(approx.reshape(-1, 2))
    return out


def _to_svg(polylines: list[np.ndarray], w: int, h: int) -> str:
    paths = []
    for pl in polylines:
        if len(pl) < 2:
            continue
        d = "M " + " L ".join(f"{int(x)} {int(y)}" for x, y in pl)
        paths.append(f'<path d="{d}" />')
    body = "\n".join(paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n<rect width="{w}" height="{h}" fill="white"/>\n'
        f'<g fill="none" stroke="black" stroke-width="1.2" '
        f'stroke-linejoin="round" stroke-linecap="round">\n{body}\n</g>\n</svg>'
    )


def _to_dxf(polylines: list[np.ndarray], h: int, scale: float) -> bytes:
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    doc.layers.add("PATTERN", color=7)
    for pl in polylines:
        if len(pl) < 2:
            continue
        pts = [(float(x) * scale, float(h - y) * scale) for x, y in pl]
        msp.add_lwpolyline(pts, close=False, dxfattribs={"layer": "PATTERN"})
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def process_centerline(data: bytes, p: CenterlineParams) -> CenterlineResult:
    mask, w, h = _binary_from_photo(data, p)

    skel = skeletonize(mask > 0)
    polylines = _trace_skeleton(skel, p.min_branch)
    polylines = _simplify(polylines, p.simplify)

    scale = 1.0
    if p.target_width_mm and p.target_width_mm > 0:
        scale = p.target_width_mm / w

    svg = _to_svg(polylines, w, h)
    dxf = _to_dxf(polylines, h, scale)

    skel_img = (skel * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", 255 - skel_img)  # oq fon, qora chiziq
    skeleton_png = buf.tobytes() if ok else b""

    total_pts = int(sum(len(pl) for pl in polylines))
    stats = {
        "width_px": w, "height_px": h,
        "lines": len(polylines), "points": total_pts,
        "scale_mm_per_px": round(scale, 5),
    }
    return CenterlineResult(svg=svg, dxf=dxf, skeleton_png=skeleton_png, stats=stats)
