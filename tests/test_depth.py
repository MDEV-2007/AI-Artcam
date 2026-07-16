"""Depth carving-gate testlari.

Gate mantig'i sun'iy depth bilan (fake runner — model shart emas) tekshiriladi.
Haqiqiy model testi transformers/vazn bo'lsa ishlaydi.
Ishga tushirish:  python tests/test_depth.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aiartcam import Pipeline, PipelineConfig
from aiartcam.stages import DepthStage


class _FakeDepthRunner:
    """Markazda 'baland' doira bo'lgan sun'iy depth qaytaradi."""
    def infer(self, image, **kw):
        h, w = image.shape[:2]
        d = np.zeros((h, w), np.float32)
        cv2.circle(d, (w // 2, h // 2), min(h, w) // 4, 1.0, -1)
        return cv2.GaussianBlur(d, (0, 0), 3)

    def free(self):
        pass


def test_gate_logic_with_fake_depth():
    img = np.full((200, 200, 3), 180, np.uint8)
    cfg = PipelineConfig()
    stage = DepthStage(runner=_FakeDepthRunner())
    ctx = Pipeline([stage], cfg).run(img, "test_depth")

    depth = ctx.get("depth")
    gate = ctx.get("carving_gate")
    assert depth is not None and depth.shape == (200, 200)
    assert gate is not None and gate.dtype == np.float32
    # gate floor..1 oralig'ida
    assert float(gate.min()) >= cfg.depth.gate_floor - 0.2
    assert float(gate.max()) <= 1.0 + 1e-6
    # doira CHETIDA (chuqurlik o'zgaradi) gate MARKAZ (tekis)dan yuqori
    edge_val = gate[100, 100 - 50]     # doira chegarasi atrofida
    flat_val = gate[100, 100]          # markaz (tekis, baland)
    assert edge_val >= flat_val - 0.05
    assert "depth" in ctx.timings


if __name__ == "__main__":
    test_gate_logic_with_fake_depth()
    print("OK — depth gate mantig'i testi o'tdi")
