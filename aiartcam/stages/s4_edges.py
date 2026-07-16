"""Stage 4 — deep edge detection (PiDiNet).

Adaptiv threshold o'rniga o'rgatilgan edge detektor. Yog'och tolasi/soya/
yaltirashni semantik bostirib, o'yma chetlarini beradi. Segmentatsiya
maskasi mavjud bo'lsa, fon edge'lari nolga tushiriladi.

Chiqish (ctx.data):
  - "edge_map" : float32 [0,1] edge ehtimollik xaritasi (H,W)
"""

from __future__ import annotations

import numpy as np

from ..config import PipelineConfig
from ..pipeline import Context


class EdgeStage:
    name = "edges"

    def __init__(self, runner=None):
        self._runner = runner

    def enabled(self, cfg: PipelineConfig) -> bool:
        return cfg.edges.enabled and cfg.edges.model in ("pidinet", "teed")

    def _get_runner(self, cfg: PipelineConfig):
        if self._runner is not None:
            return self._runner, False
        if cfg.edges.model == "teed":
            from ..models.teed import TEEDRunner
            return TEEDRunner(fp16=cfg.fp16), True
        from ..models.pidinet import PiDiNetRunner
        return PiDiNetRunner(fp16=cfg.fp16), True

    def run(self, ctx: Context) -> None:
        cfg = ctx.cfg.edges
        runner, owned = self._get_runner(ctx.cfg)
        try:
            edge = runner.infer(ctx.image, detect_resolution=cfg.detect_resolution)
        finally:
            if owned:
                runner.free()

        # Segmentatsiya maskasi bo'lsa — fon edge'larini o'chiramiz
        mask = ctx.get("mask")
        if mask is not None and mask.shape == edge.shape:
            edge = edge * mask

        # Depth carving-gate bo'lsa — tekstura-edge'larni susaytiramiz
        gate = ctx.get("carving_gate")
        gated = False
        if gate is not None and gate.shape == edge.shape:
            edge = edge * gate
            gated = True

        ctx.set("edge_map", edge.astype(np.float32))
        ctx.data.setdefault("stats", {})["edges"] = {
            "mean": round(float(edge.mean()), 4),
            "model": cfg.model,
            "depth_gated": gated,
        }
