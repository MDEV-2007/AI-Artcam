"""Pipeline orkestratori.

Bosqichlarni ketma-ket ishga tushiradi, oraliq natijalarni keshlaydi va
har og'ir (GPU) bosqichdan keyin VRAM'ni bo'shatadi.

Bosqich = `Stage` protokoliga mos obyekt: `name`, `enabled(cfg)`, `run(ctx)`.
Bu Module 1'da faqat skelet + klassik fallback bilan ishlaydi; keyingi
modullarda AI bosqichlari (segment, edge, ...) qo'shiladi.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import OUTPUT_DIR, PipelineConfig
from .utils import gpu


@dataclass
class Context:
    """Bosqichlar orasida uzatiladigan holat."""

    cfg: PipelineConfig
    job_dir: Path
    image: np.ndarray                       # joriy ishchi rasm (RGB uint8)
    data: dict[str, Any] = field(default_factory=dict)  # maska, edge map, vektorlar...
    timings: dict[str, float] = field(default_factory=dict)
    vram: dict[str, float] = field(default_factory=dict)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


class Stage(Protocol):
    name: str

    def enabled(self, cfg: PipelineConfig) -> bool: ...

    def run(self, ctx: Context) -> None: ...


class Pipeline:
    def __init__(self, stages: list[Stage], cfg: PipelineConfig | None = None):
        self.stages = stages
        self.cfg = cfg or PipelineConfig()

    def run(self, image: np.ndarray, job_id: str) -> Context:
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        ctx = Context(cfg=self.cfg, job_dir=job_dir, image=image)

        for stage in self.stages:
            if not stage.enabled(self.cfg):
                continue
            gpu.reset_peak_vram()
            t0 = time.perf_counter()
            try:
                stage.run(ctx)
            except Exception as e:  # bosqich xatosi butun ishni to'xtatmasin
                ctx.data.setdefault("errors", []).append(f"{stage.name}: {e}")
                raise
            finally:
                gpu.free_vram()  # har bosqichdan keyin VRAM'ni bo'shatamiz
            ctx.timings[stage.name] = round((time.perf_counter() - t0) * 1000, 1)
            ctx.vram[stage.name] = round(gpu.peak_vram_mb(), 1)

        return ctx

    def describe(self) -> list[str]:
        return [s.name for s in self.stages]
