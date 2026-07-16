"""Vektor topologiyasini tozalash (shapely).

Module 5 doirasi: qisqa (shovqin) chiziqlarni uzunligi bo'yicha tashlash va
juda yaqin takroriy nuqtalarni tozalash. Keyingi kengaytirish: chorraha
tuzatish, uzilishlarni ulash, simmetriya tiklash.
"""

from __future__ import annotations

import numpy as np


def polyline_length(pl: np.ndarray) -> float:
    if len(pl) < 2:
        return 0.0
    d = np.diff(pl.astype(np.float64), axis=0)
    return float(np.sqrt((d ** 2).sum(axis=1)).sum())


def filter_short(polylines: list[np.ndarray], min_length: float) -> list[np.ndarray]:
    """Umumiy uzunligi min_length (px) dan qisqa chiziqlarni tashlaydi."""
    if min_length <= 0:
        return polylines
    return [pl for pl in polylines if polyline_length(pl) >= min_length]


def _dir_at(pts: np.ndarray, at_end: bool, span: int = 4) -> np.ndarray:
    """Poliliniyaning uchidagi (yoki boshidagi) yo'nalish birlik vektori."""
    n = len(pts)
    if at_end:
        v = pts[-1] - pts[max(0, n - span)]
    else:
        v = pts[min(span - 1, n - 1)] - pts[0]
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-9 else v


def bridge_gaps(polylines: list[np.ndarray], max_gap: float,
                max_angle_deg: float = 75.0) -> list[np.ndarray]:
    """Uzuq chiziq uchlarini ulab, fragmentlarni uzluksiz egrilarga birlashtiradi.

    Yaqin (max_gap px) va yo'nalishi mos (max_angle_deg) uchlarni ochko'zlik
    bilan bog'laydi. cKDTree bilan uch juftlari topiladi.
    """
    if max_gap <= 0:
        return polylines
    from scipy.spatial import cKDTree

    chains: list = [np.asarray(p, dtype=np.float64) for p in polylines if len(p) >= 2]
    cos_thr = np.cos(np.deg2rad(max_angle_deg))

    changed = True
    while changed:
        changed = False
        eps, meta = [], []               # uchlar va (chain_idx, is_end)
        for ci, ch in enumerate(chains):
            eps.append(ch[0]);  meta.append((ci, False))
            eps.append(ch[-1]); meta.append((ci, True))
        if len(eps) < 2:
            break
        arr = np.array(eps)
        tree = cKDTree(arr)

        cand = []
        for i, j in tree.query_pairs(max_gap):
            ci = meta[i][0]; cj = meta[j][0]
            if ci != cj:
                cand.append((float(np.hypot(*(arr[i] - arr[j]))), i, j))
        cand.sort()

        used: set = set()
        for _d, i, j in cand:
            ci, ei = meta[i]
            cj, ej = meta[j]
            if ci in used or cj in used or ci == cj:
                continue
            A = chains[ci]
            B = chains[cj]
            # A ni ulash uchi TAILda, B ni ulash uchi HEADda bo'lsin
            if not ei:
                A = A[::-1]
            if ej:
                B = B[::-1]
            # yo'nalish mosligi (uzluksizlik)
            dA = _dir_at(A, at_end=True)
            dB = _dir_at(B, at_end=False)
            if float(np.dot(dA, dB)) < cos_thr:
                continue
            chains[ci] = np.vstack([A, B])
            chains[cj] = None
            used.add(ci); used.add(cj)
            changed = True
        chains = [c for c in chains if c is not None]

    return chains


def stats(polylines: list[np.ndarray]) -> dict:
    lengths = [polyline_length(pl) for pl in polylines]
    return {
        "lines": len(polylines),
        "points": int(sum(len(pl) for pl in polylines)),
        "total_length_px": round(float(sum(lengths)), 1),
    }
