"""Module 4 — normalizatsiya testlari (model shart emas).

imageops va NormalizeStage sun'iy rasmda ishlaydi.
Ishga tushirish:  python tests/test_normalize.py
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
from aiartcam.stages import NormalizeStage
from aiartcam.utils import imageops


def _img() -> np.ndarray:
    # notekis yorug'lik + yaltirash + tekstura taqlidi
    img = np.full((256, 256, 3), 150, np.uint8)
    cv2.circle(img, (128, 128), 60, (60, 60, 60), 3)
    img[:60, :60] = 255                                # yaltirash dog'i
    grad = np.tile(np.linspace(0, 80, 256, dtype=np.uint8), (256, 1))
    img = cv2.add(img, cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR))  # yorug'lik gradienti
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def test_flat_field_shape():
    gray = cv2.cvtColor(_img(), cv2.COLOR_RGB2GRAY)
    out = imageops.flat_field(gray, sigma=25)
    assert out.shape == gray.shape and out.dtype == np.uint8


def test_guided_filter_smooths():
    gray = cv2.cvtColor(_img(), cv2.COLOR_RGB2GRAY)
    noisy = cv2.add(gray, (np.random.rand(*gray.shape) * 30).astype(np.uint8))
    out = imageops.guided_filter(noisy, radius=4)
    # guided filter dispersiyani kamaytirishi kerak
    assert float(out.std()) <= float(noisy.std()) + 1.0
    assert out.shape == gray.shape


def test_deglare_removes_highlight():
    bgr = cv2.cvtColor(_img(), cv2.COLOR_RGB2BGR)
    out = imageops.deglare(bgr)
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    # to'yingan (255) piksellar kamaygan bo'lishi kerak
    assert int((g >= 245).sum()) < int((cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) >= 245).sum())


def test_normalize_stage():
    cfg = PipelineConfig()
    ctx = Pipeline([NormalizeStage()], cfg).run(_img(), "test_normalize")
    norm = ctx.get("normalized")
    assert norm is not None and norm.shape == _img().shape
    assert norm.dtype == np.uint8
    assert "normalize" in ctx.timings


if __name__ == "__main__":
    for fn in [test_flat_field_shape, test_guided_filter_smooths,
               test_deglare_removes_highlight, test_normalize_stage]:
        fn()
        print("OK:", fn.__name__)
    print("Barcha normalize testlari o'tdi")
