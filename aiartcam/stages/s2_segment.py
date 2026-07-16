"""Stage 2 — semantik segmentatsiya (U²-Net).

Naqsh/eshikni fon (devor, pol, plastik parda atrofi)dan ajratadi. Bu — eng
katta aniqlik yutug'i: keyingi bosqichlar (edge, vector) faqat naqsh
piksellari ustida ishlaydi, fon soxta konturlar bermaydi.

Chiqish (ctx.data):
  - "mask"        : float32 [0,1] saliency maska (H,W)
  - "mask_bin"    : uint8 {0,255} qattiq maska
  - "segmented"   : RGB rasm, fon oq qilingan (keyingi bosqichlar uchun)
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import PipelineConfig
from ..models.u2net import U2NetRunner
from ..pipeline import Context


class SegmentStage:
    name = "segment"

    def __init__(self, runner: U2NetRunner | None = None):
        # runner ixtiyoriy — test/DI uchun ulash mumkin
        self._runner = runner

    def enabled(self, cfg: PipelineConfig) -> bool:
        return cfg.segment.enabled and cfg.segment.model == "u2net"

    def run(self, ctx: Context) -> None:
        cfg = ctx.cfg.segment
        runner = self._runner or U2NetRunner(fp16=ctx.cfg.fp16)
        try:
            mask = runner.infer(ctx.image)             # float32 [0,1] (H,W)
        finally:
            if self._runner is None:
                runner.free()                          # VRAM/xotira bo'shatish

        if cfg.feather > 0:
            k = cfg.feather * 2 + 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)

        mask_bin = (mask >= cfg.threshold).astype(np.uint8) * 255

        # Fonni oq qilamiz (keyingi bosqichlar uchun toza kirish)
        m3 = mask[..., None]
        segmented = (ctx.image.astype(np.float32) * m3
                     + 255.0 * (1.0 - m3)).astype(np.uint8)

        ctx.set("mask", mask)
        ctx.set("mask_bin", mask_bin)
        ctx.set("segmented", segmented)
        ctx.image = segmented                          # zanjirdagi keyingi kirish

        fg = float((mask >= cfg.threshold).mean())
        ctx.data.setdefault("stats", {})["segment"] = {
            "foreground_pct": round(100 * fg, 1),
        }
