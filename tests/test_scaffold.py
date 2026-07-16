"""Module 1 skeleti uchun smoke testlar.

Model yuklab olishni talab qilmaydi — faqat skelet + klassik fallback.
Ishga tushirish:  python -m pytest tests/test_scaffold.py -v
                  yoki:  python tests/test_scaffold.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aiartcam import Pipeline, PipelineConfig
from aiartcam.stages import ClassicalEnhanceStage
from aiartcam.utils import gpu


def _sample_image() -> np.ndarray:
    """Sun'iy 'naqsh' rasm (RGB uint8)."""
    img = np.full((256, 384, 3), 235, np.uint8)
    import cv2
    cv2.circle(img, (192, 128), 70, (40, 40, 40), 3)
    cv2.rectangle(img, (60, 40), (324, 216), (40, 40, 40), 3)
    return img


def test_gpu_utils():
    assert gpu.torch_available() is True
    # Bu mashinada CUDA bor — lekin test qat'iy talab qilmaydi
    assert isinstance(gpu.device(), str)
    assert gpu.device() in ("cuda", "cpu")
    gpu.free_vram()  # xato bermasligi kerak


def test_config_defaults():
    cfg = PipelineConfig()
    assert cfg.max_dim > 0
    assert cfg.segment.model in ("u2net", "sam2")
    assert cfg.edges.lo < cfg.edges.hi


def test_pipeline_classical_fallback():
    cfg = PipelineConfig()
    cfg.edges.model = "classical"      # AI o'rniga klassik yo'l
    pipe = Pipeline([ClassicalEnhanceStage()], cfg)
    ctx = pipe.run(_sample_image(), job_id="test_smoke")

    lineart = ctx.get("lineart")
    edge = ctx.get("edge_map")
    assert lineart is not None and lineart.ndim == 2
    assert edge is not None and edge.dtype == np.float32
    assert 0.0 <= float(edge.min()) and float(edge.max()) <= 1.0
    assert "classical_enhance" in ctx.timings
    assert ctx.timings["classical_enhance"] >= 0


if __name__ == "__main__":
    test_gpu_utils()
    test_config_defaults()
    test_pipeline_classical_fallback()
    print("OK — barcha smoke testlar o'tdi")
    print("device:", gpu.device(), "| GPU:", gpu.gpu_name())
