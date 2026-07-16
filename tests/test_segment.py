"""Module 2 — U²-Net segmentatsiya testlari.

Model vaznini talab qiladi (aiartcam/weights/u2net.onnx). Vazn yo'q bo'lsa
testlar skip qilinadi.
Ishga tushirish:  python tests/test_segment.py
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
from aiartcam.models.u2net import U2NET_PATH, U2NetRunner
from aiartcam.stages import SegmentStage

_HAS_WEIGHTS = U2NET_PATH.exists()


def _door_or_synthetic() -> np.ndarray:
    door = ROOT / "door.jpg"
    if door.exists():
        return cv2.cvtColor(cv2.imread(str(door)), cv2.COLOR_BGR2RGB)
    img = np.full((512, 384, 3), 200, np.uint8)
    cv2.rectangle(img, (80, 80), (304, 432), (90, 60, 40), -1)  # markazda "obyekt"
    return img


def test_runner_mask_shape_and_range():
    if not _HAS_WEIGHTS:
        print("SKIP: u2net.onnx yo'q"); return
    img = _door_or_synthetic()
    r = U2NetRunner()
    mask = r.infer(img)
    r.free()
    assert mask.shape == img.shape[:2]
    assert mask.dtype == np.float32
    assert 0.0 <= float(mask.min()) and float(mask.max()) <= 1.0 + 1e-6


def test_segment_stage_outputs():
    if not _HAS_WEIGHTS:
        print("SKIP: u2net.onnx yo'q"); return
    img = _door_or_synthetic()
    cfg = PipelineConfig()
    ctx = Pipeline([SegmentStage()], cfg).run(img, "test_segment")

    mask = ctx.get("mask")
    seg = ctx.get("segmented")
    assert mask is not None and mask.shape == img.shape[:2]
    assert seg is not None and seg.shape == img.shape
    assert ctx.get("mask_bin").dtype == np.uint8
    # segmentatsiyadan keyin ctx.image yangilangan bo'lishi kerak
    assert ctx.image.shape == img.shape
    assert "segment" in ctx.timings


if __name__ == "__main__":
    if not _HAS_WEIGHTS:
        print("u2net.onnx topilmadi — avval modelni yuklab oling.")
        sys.exit(0)
    test_runner_mask_shape_and_range()
    test_segment_stage_outputs()
    print("OK — segmentatsiya testlari o'tdi")
