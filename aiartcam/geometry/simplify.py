"""Poliliniya soddalashtirish (ortiqcha nuqtalarni olib tashlash)."""

from __future__ import annotations

import cv2
import numpy as np


def douglas_peucker(polylines: list[np.ndarray], eps: float,
                    closed: bool = False) -> list[np.ndarray]:
    """Har poliliniyani Douglas-Peucker bilan soddalashtiradi (eps px)."""
    if eps <= 0:
        return polylines
    out = []
    for pl in polylines:
        if len(pl) < 3:
            out.append(pl)
            continue
        approx = cv2.approxPolyDP(pl.reshape(-1, 1, 2).astype(np.int32), eps, closed)
        out.append(approx.reshape(-1, 2))
    return out
