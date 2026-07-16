"""Potrace dvigateli: binar maska → silliq egri (Bézier) konturlar.

To'ldirilgan sohalar chegarasini silliq egri chiziqlarga aylantiradi
(profiling/pocketing uchun yaxshi). `potracer` (sof-python) ishlatiladi.

Chiqish: har biri Nx2 [x,y] poliliniya (egri chiziqlar nuqtalarga tekislangan)
+ ixtiyoriy Bézier segmentlari (DXF SPLINE uchun keyinroq).
"""

from __future__ import annotations

import numpy as np


def trace(mask: np.ndarray, turdsize: int = 4, alphamax: float = 1.0,
          bezier_steps: int = 6) -> list[np.ndarray]:
    """uint8/{0,255} maska → poliliniyalar ro'yxati (egri nuqtalarga tekislangan)."""
    import potrace

    bitmap = potrace.Bitmap(mask > 0)
    path = bitmap.trace(turdsize=turdsize, alphamax=alphamax)

    def _pt(p) -> tuple[float, float]:
        return (float(p.x), float(p.y))

    polylines: list[np.ndarray] = []
    for curve in path:
        pts: list[tuple[float, float]] = [_pt(curve.start_point)]
        for seg in curve:
            if seg.is_corner:
                pts.append(_pt(seg.c))
                pts.append(_pt(seg.end_point))
            else:
                # kubik Bézier — nuqtalarga tekislaymiz
                p0 = np.array(pts[-1], np.float64)
                p1 = np.array(_pt(seg.c1), np.float64)
                p2 = np.array(_pt(seg.c2), np.float64)
                p3 = np.array(_pt(seg.end_point), np.float64)
                for i in range(1, bezier_steps + 1):
                    t = i / bezier_steps
                    b = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
                         + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
                    pts.append((float(b[0]), float(b[1])))
        if len(pts) >= 2:
            polylines.append(np.array(pts))
    return polylines
