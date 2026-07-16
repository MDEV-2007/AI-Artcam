"""Silliq egri chiziq (B-spline) moslash.

Burchakli poliliniyalarni silliq egri chiziqlarga aylantiradi — "chizilgan"
dizayner ko'rinishiga yaqinlashtiradi va CNC toolpath uchun silliqroq.
scipy splprep (B-spline) ishlatiladi.

Eslatma: silliqlash MAVJUD chiziqni chiroyli qiladi; yo'q detalni O'YLAB
TOPMAYDI. Bu — ko'rinish (smoothness) richagi, aniqlik richagi emas.
"""

from __future__ import annotations

import numpy as np


def _dedup(pl: np.ndarray) -> np.ndarray:
    keep = [0]
    for i in range(1, len(pl)):
        if pl[i, 0] != pl[keep[-1], 0] or pl[i, 1] != pl[keep[-1], 1]:
            keep.append(i)
    return pl[keep]


def smooth_polyline(pl: np.ndarray, smooth: float = 1.5,
                    closed: bool = False, density: float = 1.0) -> np.ndarray:
    """Bitta poliliniyani B-spline bilan silliqlaydi.

    smooth  — silliqlik kuchi (0 = interpolatsiya; katta = silliqroq)
    density — chiqish nuqta zichligi (1.0 = ~asl uzunlikcha)
    """
    from scipy.interpolate import splev, splprep

    pl = _dedup(np.asarray(pl, dtype=np.float64))
    n = len(pl)
    if n < 4:
        return pl
    k = min(3, n - 1)
    x, y = pl[:, 0], pl[:, 1]
    try:
        tck, _ = splprep([x, y], s=smooth * n, k=k, per=1 if closed else 0)
    except Exception:
        return pl
    out_n = max(n, int(n * density))
    u = np.linspace(0.0, 1.0, out_n)
    sx, sy = splev(u, tck)
    return np.stack([sx, sy], axis=1)


def smooth(polylines: list[np.ndarray], smooth_factor: float = 1.5,
           closed: bool = False, min_pts: int = 4) -> list[np.ndarray]:
    """Barcha poliliniyalarni silliqlaydi (qisqalari o'zgarmaydi)."""
    out = []
    for pl in polylines:
        if len(pl) >= min_pts:
            out.append(smooth_polyline(pl, smooth_factor, closed))
        else:
            out.append(pl)
    return out
