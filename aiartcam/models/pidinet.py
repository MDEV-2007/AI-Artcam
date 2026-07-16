"""PiDiNet deep edge detector (torch / CUDA).

Adaptiv threshold o'rniga o'rgatilgan edge detektor: yog'och tolasi, soya va
yaltirashni *semantik* ravishda e'tiborsiz qoldirib, faqat haqiqiy o'yma
chetlarini beradi. threshold buni hech qachon qila olmaydi.

Backend: `controlnet_aux.PidiNetDetector` (vaznlar HuggingFace
`lllyasviel/Annotators` dan avtomatik yuklanadi). torch CUDA 12.6 da ishlaydi.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .base import ModelRunner

HF_REPO = "lllyasviel/Annotators"


def _import_pidinet_detector():
    """PidiNetDetector'ni `controlnet_aux`ning to'liq __init__'ini ishga
    tushirmasdan import qiladi.

    Sabab: paketning __init__.py barcha 19 detektorni eager import qiladi,
    jumladan Python 3.14'da buzilgan `mediapipe`ni — bu butun importni yiqitadi.
    Yechim: bo'sh parent modulni sys.modules'ga qo'yib, faqat `pidi`
    submodulini yuklaymiz (u faqat cv2/torch/einops'ga bog'liq).
    """
    import importlib.util
    import sys
    import types

    if "controlnet_aux.pidi" not in sys.modules:
        if "controlnet_aux" not in sys.modules:
            spec = importlib.util.find_spec("controlnet_aux")
            if spec is None:
                raise ImportError("controlnet_aux o'rnatilmagan.")
            pkg = types.ModuleType("controlnet_aux")
            pkg.__path__ = list(spec.submodule_search_locations or [])
            pkg.__spec__ = spec
            sys.modules["controlnet_aux"] = pkg
    from controlnet_aux.pidi import PidiNetDetector
    return PidiNetDetector


class PiDiNetRunner(ModelRunner):
    name = "pidinet"

    def _build(self):
        PidiNetDetector = _import_pidinet_detector()

        det = PidiNetDetector.from_pretrained(HF_REPO)
        # torch modelni qurilmaga ko'chirish (CUDA 12.6 ishlaydi)
        try:
            det = det.to(self.device)
        except Exception:
            pass
        return det

    def infer(self, image: np.ndarray, detect_resolution: int = 1024,
              **kw) -> np.ndarray:
        """RGB uint8 (H,W,3) → edge ehtimollik xaritasi float32 [0,1] (H,W).

        detect_resolution — model ichki ishlash aniqligi (64 ga karra).
        Chiqish asl (H,W) o'lchamiga qaytariladi.
        """
        self.load()
        h, w = image.shape[:2]
        pil = Image.fromarray(image)

        out = self._model(
            pil,
            detect_resolution=detect_resolution,
            image_resolution=max(h, w),
            safe=False,
            output_type="pil",
        )
        edge = np.asarray(out.convert("L"), dtype=np.float32) / 255.0
        if edge.shape[:2] != (h, w):
            import cv2
            edge = cv2.resize(edge, (w, h), interpolation=cv2.INTER_LINEAR)
        return edge
