"""Stage 5 — binarizatsiya va morfologik tozalash.

Edge ehtimollik xaritasini ([0,1]) toza ikki darajali chiziqqa aylantiradi.
Canny'ga o'xshash hysteresis (ikki ostona) — kuchli edge'larga ulangan zaif
edge'larni saqlaydi, ajralgan shovqinni tashlaydi.

Chiqish (ctx.data):
  - "edge_bin" : uint8 {0,255} toza chiziq maskasi (H,W)
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold

from ..config import PipelineConfig
from ..pipeline import Context


class BinarizeStage:
    name = "binarize"

    def enabled(self, cfg: PipelineConfig) -> bool:
        return cfg.edges.enabled

    def run(self, ctx: Context) -> None:
        cfg = ctx.cfg.edges
        edge = ctx.get("edge_map")
        if edge is None:
            raise ValueError("edge_map yo'q — avval EdgeStage ishlashi kerak.")

        # hysteresis: hi dan yuqori = kuchli; lo..hi = kuchliga ulangan bo'lsa saqlanadi
        strong_weak = apply_hysteresis_threshold(edge, cfg.lo, cfg.hi)
        mask = (strong_weak.astype(np.uint8)) * 255

        if cfg.close_gaps > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (cfg.close_gaps * 2 + 1, cfg.close_gaps * 2 + 1))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        # mayda ajralgan komponentlarni tashlash
        if cfg.min_area > 0:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            keep = np.zeros_like(mask)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= cfg.min_area:
                    keep[labels == i] = 255
            mask = keep

        ctx.set("edge_bin", mask)
        ctx.data.setdefault("stats", {})["binarize"] = {
            "ink_pct": round(100 * float((mask > 0).mean()), 2),
        }
