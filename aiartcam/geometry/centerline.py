"""Skelet → poliliniya (markaziy chiziq) ajratish.

Binar chiziq maskasini 1px skeletga yupqalab, skeletni tugun-tugun yurib
poliliniyalarga aylantiradi. Har naqsh chizig'i BITTA chiziq (ikki tomonlama emas).
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _neighbors(skel: np.ndarray, y: int, x: int):
    h, w = skel.shape
    for dy, dx in _NB:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
            yield ny, nx


def trace(mask: np.ndarray, min_branch: int = 12) -> list[np.ndarray]:
    """uint8/{0,255} yoki bool maska → poliliniyalar ro'yxati (har biri Nx2 [x,y])."""
    skel = skeletonize(mask > 0)

    nb_count = np.zeros(skel.shape, np.uint8)
    ys, xs = np.nonzero(skel)
    for y, x in zip(ys, xs):
        nb_count[y, x] = sum(1 for _ in _neighbors(skel, y, x))

    visited = np.zeros(skel.shape, bool)
    polylines: list[np.ndarray] = []

    def walk(sy, sx, ny, nx):
        path = [(sy, sx), (ny, nx)]
        visited[ny, nx] = True
        py, px, cy, cx = sy, sx, ny, nx
        while nb_count[cy, cx] == 2:
            nxt = None
            for wy, wx in _neighbors(skel, cy, cx):
                if (wy, wx) != (py, px) and not visited[wy, wx]:
                    nxt = (wy, wx)
                    break
            if nxt is None:
                break
            py, px, (cy, cx) = cy, cx, nxt
            visited[cy, cx] = True
            path.append((cy, cx))
        return path

    # tugunlar: uchlar (1) yoki chorrahalar (>=3)
    node_mask = skel & ((nb_count == 1) | (nb_count >= 3))
    for y, x in zip(*np.nonzero(node_mask)):
        for ny, nx in _neighbors(skel, y, x):
            if not visited[ny, nx]:
                path = walk(y, x, ny, nx)
                if len(path) >= min_branch or nb_count[y, x] == 1:
                    if len(path) >= 2:
                        polylines.append(np.array([(px, py) for py, px in path]))

    # yopiq halqalar (tugunsiz)
    for y, x in zip(*np.nonzero(skel & ~visited)):
        if visited[y, x] or nb_count[y, x] == 0:
            continue
        loop = [(y, x)]
        visited[y, x] = True
        cy, cx, py, px = y, x, -1, -1
        while True:
            nxt = None
            for wy, wx in _neighbors(skel, cy, cx):
                if (wy, wx) != (py, px) and not visited[wy, wx]:
                    nxt = (wy, wx)
                    break
            if nxt is None:
                break
            py, px, (cy, cx) = cy, cx, nxt
            visited[cy, cx] = True
            loop.append((cy, cx))
        if len(loop) >= min_branch:
            polylines.append(np.array([(px, py) for py, px in loop]))

    return polylines
