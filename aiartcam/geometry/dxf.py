"""DXF yozuvchi (ArtCAM/Carveco/Vectric mos).

- LWPOLYLINE har poliliniya uchun
- millimetr birligi, real o'lcham masshtabi
- qatlamlar (PATTERN / BORDER)
- DXF Y o'qi yuqoriga: Y ni ag'daramiz (ko'zgu bo'lmasligi uchun)
- ASCII R2010 — maksimal moslik
"""

from __future__ import annotations

import io

import ezdxf
import numpy as np


def write(polylines: list[np.ndarray], height_px: int, scale: float = 1.0,
          layer: str = "PATTERN", closed: bool = False,
          as_spline: bool = False) -> bytes:
    """Poliliniyalarni DXF'ga yozadi.

    as_spline=True — SPLINE entity (silliq egri, ArtCAM import qiladi);
    aks holda LWPOLYLINE. Y ag'dariladi (DXF Y yuqoriga).
    """
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    if layer not in doc.layers:
        doc.layers.add(layer, color=7)
    attribs = {"layer": layer}

    for pl in polylines:
        if len(pl) < 2:
            continue
        pts = [(float(x) * scale, float(height_px - y) * scale) for x, y in pl]
        if as_spline and len(pts) >= 4:
            spline = msp.add_spline(fit_points=pts, dxfattribs=attribs)
            if closed:
                spline.closed = True
        else:
            msp.add_lwpolyline(pts, close=closed, dxfattribs=attribs)

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")
