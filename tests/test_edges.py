"""Module 3 — PiDiNet deep edge + binarize testlari.

controlnet_aux va PiDiNet vaznini talab qiladi. Mavjud bo'lmasa skip.
Ishga tushirish:  python tests/test_edges.py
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
from aiartcam.stages import BinarizeStage, EdgeStage


def _has_pidinet() -> bool:
    try:
        from aiartcam.models.pidinet import _import_pidinet_detector
        _import_pidinet_detector()
        return True
    except Exception:
        return False


def _img() -> np.ndarray:
    door = ROOT / "door.jpg"
    if door.exists():
        im = cv2.cvtColor(cv2.imread(str(door)), cv2.COLOR_BGR2RGB)
        return im[230:640, 120:340]           # bitta panel
    img = np.full((320, 240, 3), 210, np.uint8)
    cv2.circle(img, (120, 160), 60, (40, 40, 40), 2)
    return img


def test_edge_and_binarize():
    if not _has_pidinet():
        print("SKIP: PiDiNet/controlnet_aux yo'q"); return
    cfg = PipelineConfig()
    cfg.edges.detect_resolution = 768
    ctx = Pipeline([EdgeStage(), BinarizeStage()], cfg).run(_img(), "test_edges")

    edge = ctx.get("edge_map")
    binimg = ctx.get("edge_bin")
    assert edge is not None and edge.dtype == np.float32
    assert 0.0 <= float(edge.min()) and float(edge.max()) <= 1.0 + 1e-6
    assert binimg is not None and binimg.dtype == np.uint8
    assert set(np.unique(binimg)).issubset({0, 255})
    # biror chiziq topilgan bo'lishi kerak (bo'sh emas)
    assert (binimg > 0).sum() > 0
    assert "edges" in ctx.timings and "binarize" in ctx.timings


if __name__ == "__main__":
    if not _has_pidinet():
        print("PiDiNet mavjud emas — skip.")
        sys.exit(0)
    test_edge_and_binarize()
    print("OK — edge+binarize testlari o'tdi")
