"""SVG yozuvchi (brauzerda ko'rish uchun)."""

from __future__ import annotations

import numpy as np


def write(polylines: list[np.ndarray], w: int, h: int,
          closed: bool = False, stroke: float = 1.2) -> str:
    parts = []
    for pl in polylines:
        if len(pl) < 2:
            continue
        d = "M " + " L ".join(f"{int(x)} {int(y)}" for x, y in pl)
        if closed:
            d += " Z"
        parts.append(f'<path d="{d}" />')
    body = "\n".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n<rect width="{w}" height="{h}" fill="white"/>\n'
        f'<g fill="none" stroke="black" stroke-width="{stroke}" '
        f'stroke-linejoin="round" stroke-linecap="round">\n{body}\n</g>\n</svg>'
    )
