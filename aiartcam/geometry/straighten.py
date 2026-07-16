"""Chiziqni to'g'rilash (geometrik naqshlar uchun).

Girih/yulduz naqshlar to'g'ri chiziqlardan iborat. Skelet/edge chiqishida
chiziqlar biroz to'lqinli bo'ladi (mayda "kink"lar). Bu modul kichik
burchakli egilishlarni olib tashlab, faqat HAQIQIY burchaklarni saqlaydi —
natijada to'lqinli chiziqlar ideal to'g'ri segmentga aylanadi.

Diqqat: bu GEOMETRIK naqsh uchun. Gul/organik naqshda ishlatilmaydi
(u yerda egri chiziqlar kerak — smooth() ishlatiladi).
"""

from __future__ import annotations

import numpy as np


def _merge_collinear(pl: np.ndarray, angle_tol_deg: float) -> np.ndarray:
    """Yo'nalish o'zgarishi angle_tol dan kichik bo'lgan tugunlarni olib tashlaydi.

    Ya'ni deyarli to'g'ri chiziqdagi oraliq nuqtalar tashlanadi, faqat
    haqiqiy burchaklar qoladi → toza to'g'ri segmentlar.
    """
    pts = np.asarray(pl, dtype=np.float64)
    if len(pts) < 3:
        return pts
    cos_tol = np.cos(np.deg2rad(angle_tol_deg))
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        a = keep[-1]
        b = pts[i]
        c = pts[i + 1]
        v1 = b - a
        v2 = c - b
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        # cosang ~ 1 → to'g'ri (kink kichik) → b ni tashlaymiz
        if cosang < cos_tol:          # haqiqiy burchak → saqlaymiz
            keep.append(b)
    keep.append(pts[-1])
    return np.array(keep)


def straighten(polylines: list[np.ndarray], angle_tol_deg: float = 8.0,
               iterations: int = 2) -> list[np.ndarray]:
    """Barcha poliliniyalarni to'g'rilaydi (kollinear kinklarni olib tashlash)."""
    if angle_tol_deg <= 0:
        return polylines
    out = []
    for pl in polylines:
        p = pl
        for _ in range(iterations):
            merged = _merge_collinear(p, angle_tol_deg)
            if len(merged) == len(p):
                break
            p = merged
        out.append(p)
    return out
