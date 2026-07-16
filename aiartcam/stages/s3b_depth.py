"""Stage 3b — Depth carving-gate (Depth Anything V2).

O'yma = geometriya, tekstura = tekis. Chuqurlik gradienti "geometriya
ishonchi"ni beradi: haqiqiy o'yiq chegaralarida yuqori, tekis yog'och
tolasida ~nol. Bu bilan edge xaritasini DARVOZALAYMIZ — tekstura-edge
susayadi, o'yma-edge saqlanadi.

Segment'dan KEYIN, Normalize'dan OLDIN ishlaydi (depth tabiiy RANGli rasmni
xohlaydi). Chiqish (ctx.data):
  - "depth"        : float32 [0,1] chuqurlik xaritasi
  - "carving_gate" : float32 [floor,1] edge darvozasi
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import PipelineConfig
from ..pipeline import Context


class DepthStage:
    name = "depth"

    def __init__(self, runner=None):
        self._runner = runner

    def enabled(self, cfg: PipelineConfig) -> bool:
        return cfg.depth.enabled

    def run(self, ctx: Context) -> None:
        cfg = ctx.cfg.depth
        runner, owned = (self._runner, False) if self._runner else (None, True)
        if runner is None:
            from ..models.depth import DepthRunner
            runner = DepthRunner(fp16=ctx.cfg.fp16)
        try:
            depth = runner.infer(ctx.image)            # float32 [0,1] (H,W)
        finally:
            if owned:
                runner.free()

        # chuqurlik gradienti = o'yiq chegaralari (tekis tolada ~0)
        d = cv2.GaussianBlur(depth, (0, 0), 1.0)
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        grad = cv2.normalize(grad, None, 0.0, 1.0, cv2.NORM_MINMAX)

        # yumshoq darvoza: floor..1 (tekstura joylari floor'da susayadi, o'yiq to'liq)
        gate = np.clip(grad * cfg.gate_scale + cfg.gate_floor, 0.0, 1.0)
        if cfg.gate_blur > 0:
            k = cfg.gate_blur * 2 + 1
            gate = cv2.GaussianBlur(gate, (k, k), 0)

        ctx.set("depth", depth)
        ctx.set("carving_gate", gate.astype(np.float32))
        ctx.data.setdefault("stats", {})["depth"] = {
            "depth_std": round(float(depth.std()), 3),
            "gate_mean": round(float(gate.mean()), 3),
        }
