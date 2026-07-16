"""Stage 6 — vektorlash + topologiya + eksport.

Toza binar chiziq maskasidan (edge_bin) CNC geometriyasini ishlab chiqaradi:
  - engine="centerline" — skelet markaziy chiziq (bitta chiziq, engraving uchun)
  - engine="potrace"    — silliq egri konturlar (profiling/pocketing uchun)
soddalashtirish + qisqa chiziqlarni tashlash + SVG/DXF eksport.

Chiqish (ctx.data):
  - "polylines" : list[np.ndarray]  (Nx2 [x,y])
  - "svg" : str
  - "dxf" : bytes
"""

from __future__ import annotations

import numpy as np

from ..config import PipelineConfig
from ..geometry import (centerline, curves, dxf, potrace_engine, simplify,
                        straighten as straighten_mod, svg, topology)
from ..pipeline import Context


class VectorizeStage:
    name = "vectorize"

    def enabled(self, cfg: PipelineConfig) -> bool:
        return True

    def run(self, ctx: Context) -> None:
        cfg = ctx.cfg.vectorize
        mask = ctx.get("edge_bin")
        if mask is None:
            raise ValueError("edge_bin yo'q — avval Edge/Binarize ishlashi kerak.")
        h, w = mask.shape[:2]

        closed = cfg.engine == "potrace"
        if cfg.engine == "potrace":
            polylines = potrace_engine.trace(mask)
        else:
            polylines = centerline.trace(mask, min_branch=cfg.min_branch)

        polylines = topology.filter_short(polylines, min_length=cfg.min_branch)

        # uzuq fragmentlarni ulash (uzluksiz egri hosil qilish)
        if cfg.bridge_gap and cfg.bridge_gap > 0 and not closed:
            polylines = topology.bridge_gaps(polylines, cfg.bridge_gap,
                                             cfg.bridge_angle)

        # to'g'rilash (geometrik naqsh) — xom skeletdagi mayda kinklarni olib
        # tashlab to'lqinli chiziqni to'g'ri segmentga aylantiradi (DP'dan OLDIN)
        if cfg.straighten and cfg.straighten > 0:
            polylines = straighten_mod.straighten(polylines, cfg.straighten)

        polylines = simplify.douglas_peucker(polylines, cfg.simplify, closed=closed)

        # silliq egri (B-spline) — organik naqsh uchun (to'g'rilash bilan birga emas)
        if cfg.smooth and cfg.smooth > 0:
            polylines = curves.smooth(polylines, cfg.smooth, closed=closed)

        scale = 1.0
        if cfg.target_width_mm and cfg.target_width_mm > 0:
            scale = cfg.target_width_mm / w

        svg_str = svg.write(polylines, w, h, closed=closed)
        dxf_bytes = dxf.write(polylines, h, scale=scale, closed=closed,
                              as_spline=cfg.as_spline)

        ctx.set("polylines", polylines)
        ctx.set("svg", svg_str)
        ctx.set("dxf", dxf_bytes)

        st = topology.stats(polylines)
        st["scale_mm_per_px"] = round(scale, 5)
        st["engine"] = cfg.engine
        ctx.data.setdefault("stats", {})["vectorize"] = st
