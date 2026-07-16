"""Klassik fallback bosqichi (model shart emas).

Mavjud `app/enhance.py` yadrosini o'rab, pipeline skeletini AI modellarsiz
ham ishlashini ta'minlaydi. AI bosqichlari (segment, edge) mavjud bo'lmasa
yoki o'chirilgan bo'lsa, natija baribir chiqadi (§32 xato tiklash siyosati).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from ..config import PipelineConfig
from ..pipeline import Context

# app/ paketidagi mavjud enhance yadrosini import qilamiz
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class ClassicalEnhanceStage:
    """Flat-field + CLAHE + XDoG line-art (mavjud enhance.py orqali)."""

    name = "classical_enhance"

    def enabled(self, cfg: PipelineConfig) -> bool:
        # AI edge bosqichi o'chirilgan yoki "classical" tanlangan bo'lsa ishlaydi
        return (not cfg.edges.enabled) or cfg.edges.model == "classical"

    def run(self, ctx: Context) -> None:
        from app.enhance import EnhanceParams, enhance

        ok, buf = cv2.imencode(".png", cv2.cvtColor(ctx.image, cv2.COLOR_RGB2BGR))
        out = enhance(buf.tobytes(), EnhanceParams(
            flat_sigma=ctx.cfg.normalize.flat_sigma))

        arr = np.frombuffer(out["lineart"], np.uint8)
        lineart = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        ctx.set("lineart", lineart)
        ctx.set("edge_map", (255 - lineart).astype(np.float32) / 255.0)
