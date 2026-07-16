"""Module 5 — geometriya (vektorlash, soddalashtirish, DXF) testlari.

Model talab qilmaydi — sun'iy binar maskada ishlaydi.
Ishga tushirish:  python tests/test_geometry.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import ezdxf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aiartcam.geometry import centerline, dxf, potrace_engine, simplify, svg, topology


def _mask() -> np.ndarray:
    m = np.zeros((240, 320), np.uint8)
    cv2.rectangle(m, (40, 40), (280, 200), 255, 2)   # to'rtburchak chiziq
    cv2.line(m, (40, 120), (280, 120), 255, 2)       # gorizontal chiziq
    return m


def test_centerline_trace():
    pls = centerline.trace(_mask(), min_branch=5)
    assert len(pls) >= 1
    assert all(pl.shape[1] == 2 for pl in pls)


def test_simplify_reduces_points():
    pls = centerline.trace(_mask(), min_branch=5)
    before = sum(len(p) for p in pls)
    simp = simplify.douglas_peucker(pls, eps=2.0)
    after = sum(len(p) for p in simp)
    assert after <= before


def test_potrace_trace():
    pls = potrace_engine.trace(_mask())
    assert len(pls) >= 1


def test_dxf_valid_and_mm():
    pls = centerline.trace(_mask(), min_branch=5)
    data = dxf.write(pls, height_px=240, scale=0.5)
    doc = ezdxf.read(io.StringIO(data.decode()))
    ents = list(doc.modelspace())
    assert len(ents) == len([p for p in pls if len(p) >= 2])
    assert doc.units == 4  # mm


def test_svg_wellformed():
    pls = centerline.trace(_mask(), min_branch=5)
    s = svg.write(pls, 320, 240)
    assert s.startswith("<svg") and "</svg>" in s


def test_topology_filter_and_length():
    pls = centerline.trace(_mask(), min_branch=5)
    st = topology.stats(pls)
    assert st["lines"] == len(pls)
    kept = topology.filter_short(pls, min_length=1000)  # juda uzun ostona
    assert len(kept) <= len(pls)


def test_bridge_gaps_merges_collinear():
    # bir chiziqda yotgan, orasida bo'shliq bo'lgan ikki bo'lak → bittaga ulanadi
    a = np.array([[0, 0], [20, 0], [40, 0]])
    b = np.array([[50, 0], [70, 0], [90, 0]])
    merged = topology.bridge_gaps([a, b], max_gap=15, max_angle_deg=75)
    assert len(merged) == 1
    assert len(merged[0]) == 6

    # bo'shliq juda katta → ulanmaydi
    far = topology.bridge_gaps([a, b + [200, 0]], max_gap=15)
    assert len(far) == 2


def test_curves_smooth_runs():
    from aiartcam.geometry import curves
    pl = np.array([[0, 0], [10, 5], [20, 0], [30, 5], [40, 0]])
    s = curves.smooth([pl], smooth_factor=1.0)
    assert len(s) == 1 and s[0].shape[1] == 2


if __name__ == "__main__":
    for fn in [test_centerline_trace, test_simplify_reduces_points,
               test_potrace_trace, test_dxf_valid_and_mm,
               test_svg_wellformed, test_topology_filter_and_length,
               test_bridge_gaps_merges_collinear, test_curves_smooth_runs]:
        fn()
        print("OK:", fn.__name__)
    print("Barcha geometriya testlari o'tdi")
