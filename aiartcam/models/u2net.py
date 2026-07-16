"""U²-Net salient-object segmentatsiya (ONNX Runtime, CUDA EP).

Naqsh/eshikni fon (devor, pol, plastik parda)dan ajratadi — bu keyingi
bosqichlarga (edge, vector) faqat naqsh piksellari borishini ta'minlaydi va
soxta konturlarning asosiy manbasini ildizidan yo'q qiladi.

Model: U²-Net (xuebinqin/U-2-Net), ONNX ko'rinishida onnxruntime orqali.
Kirish: 320x320, ImageNet normalizatsiyasi. Chiqish: saliency maska [0,1].
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from ..config import WEIGHTS_DIR
from .base import ModelRunner

# Eslatma (Python 3.14 muhiti): onnxruntime-gpu 1.27 CUDA 13 + cuDNN 9 talab qiladi,
# bizda esa CUDA 12.6 (torch). Shuning uchun ONNX modellar CPU'da ishlaydi
# (U²-Net 320x320'da ~0.2s — yetarli). Og'ir modellar torch/CUDA'da ishlaydi.
# GPU ONNX'ni yoqish uchun: AIARTCAM_ORT_GPU=1 (CUDA 13 o'rnatilgan bo'lsa).
_ORT_GPU = os.environ.get("AIARTCAM_ORT_GPU", "0") == "1"

# U²-Net (onnx) — rembg'ning barqaror release fayli
U2NET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
U2NET_MD5 = "60024c5c889badc19c04ad937298a77b"
U2NET_PATH = WEIGHTS_DIR / "u2net.onnx"

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_SIZE = 320


class U2NetRunner(ModelRunner):
    name = "u2net"

    def __init__(self, weights: str | Path | None = None, fp16: bool = True):
        super().__init__(weights or U2NET_PATH, fp16)

    def _build(self):
        import onnxruntime as ort

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if (_ORT_GPU and self.device == "cuda") else ["CPUExecutionProvider"])
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3  # ortiqcha CUDA fallback ogohlantirishlarini bostirish
        sess = ort.InferenceSession(str(self.weights), sess_options=so,
                                    providers=providers)
        self._input_name = sess.get_inputs()[0].name
        return sess

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        # image: RGB uint8 (H,W,3)
        im = cv2.resize(image, (_SIZE, _SIZE), interpolation=cv2.INTER_LANCZOS4)
        ary = im.astype(np.float32)
        m = ary.max()
        ary = ary / (m if m > 0 else 1.0)
        ary = (ary - _MEAN) / _STD
        ary = ary.transpose(2, 0, 1)[None]          # (1,3,320,320)
        return ary.astype(np.float32)

    def infer(self, image: np.ndarray, **kw) -> np.ndarray:
        """RGB uint8 → saliency maska float32 [0,1], asl o'lchamda (H,W)."""
        self.load()
        h, w = image.shape[:2]
        inp = self._preprocess(image)
        pred = self._model.run(None, {self._input_name: inp})[0]
        pred = pred[0, 0]                            # (320,320)
        mi, ma = float(pred.min()), float(pred.max())
        pred = (pred - mi) / (ma - mi + 1e-8)
        mask = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        return mask.astype(np.float32)
