"""Stage 3 — yorug'lik / soya / yaltirash / yog'och tolasi normalizatsiyasi.

Deep-edge (Stage 4) dan OLDIN ishlaydi va unga tozaroq kirish beradi:
  1. de-glare — yaltirash/aks etishni inpaint
  2. flat-field — notekis yorug'lik/katta soyalarni tekislash
  3. tekstura bostirish — guided/bilateral (chetni saqlab yog'och tolasini yo'qotadi)
  4. CLAHE — mahalliy kontrast (relief detalini chiqaradi)

Kirish/chiqish: ctx.image (RGB uint8). Chiqish — tozalangan kulrang RGB'ga
stack qilingan (edge detektori uchun tuzilma muhim, rang emas).

Chiqish (ctx.data):
  - "normalized" : RGB uint8 (tozalangan)
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import PipelineConfig
from ..pipeline import Context
from ..utils import imageops


class NormalizeStage:
    name = "normalize"

    def enabled(self, cfg: PipelineConfig) -> bool:
        return cfg.normalize.enabled

    def run(self, ctx: Context) -> None:
        cfg = ctx.cfg.normalize
        img_rgb = ctx.image
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # 1) yaltirashni olib tashlash
        if cfg.deglare:
            img_bgr = imageops.deglare(img_bgr)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 2) yorug'likni tekislash
        gray = imageops.flat_field(gray, cfg.flat_sigma)

        # 3) yog'och tolasini bostirish (chetni saqlab)
        ts = cfg.texture_suppress
        if ts == "guided":
            gray = imageops.guided_filter(gray, radius=4, eps=1e-3)
        elif ts == "bilateral":
            gray = cv2.bilateralFilter(gray, d=9, sigmaColor=60, sigmaSpace=60)
        elif ts == "rtv":
            # RTV hozircha implementatsiya qilinmagan — guided'ga qaytamiz
            gray = imageops.guided_filter(gray, radius=6, eps=2e-3)

        # 4) mahalliy kontrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        normalized = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        ctx.set("normalized", normalized)
        ctx.image = normalized       # keyingi bosqich (edge) shu tozalangan rasmni oladi
