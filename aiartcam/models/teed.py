"""TEED deep edge detector (torch / CUDA) — PiDiNet'ga muqobil.

TEED (Tiny and Efficient Edge Detector, ICCV-2023-W) — juda kichik, o'tkir va
NOZIK chiziqlarni yaxshi beradi. PiDiNet toza lekin nozik detalni yo'qotadi;
TEED ko'proq detal saqlaydi. Panelga qarab tanlanadi.

Backend: `controlnet_aux.teed.TEEDdetector` (vazn HF `fal-ai/teed` dan).
`controlnet_aux` __init__'ini chetlab, faqat `teed` submodulini yuklaymiz
(Python 3.14'da mediapipe buzuq — qarang: pidinet._import_pidinet_detector).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .base import ModelRunner

HF_REPO = "fal-ai/teed"
HF_FILE = "5_model.pth"


def _import_teed_detector():
    import importlib.util
    import sys
    import types

    if "controlnet_aux.teed" not in sys.modules:
        if "controlnet_aux" not in sys.modules:
            spec = importlib.util.find_spec("controlnet_aux")
            if spec is None:
                raise ImportError("controlnet_aux o'rnatilmagan.")
            pkg = types.ModuleType("controlnet_aux")
            pkg.__path__ = list(spec.submodule_search_locations or [])
            pkg.__spec__ = spec
            sys.modules["controlnet_aux"] = pkg
    from controlnet_aux.teed import TEEDdetector
    return TEEDdetector


class TEEDRunner(ModelRunner):
    name = "teed"

    def _build(self):
        TEEDdetector = _import_teed_detector()
        det = TEEDdetector.from_pretrained(HF_REPO, filename=HF_FILE)
        try:
            det.model = det.model.to(self.device)
        except Exception:
            pass
        return det

    def infer(self, image: np.ndarray, detect_resolution: int = 1024,
              **kw) -> np.ndarray:
        """RGB uint8 (H,W,3) → edge ehtimollik xaritasi float32 [0,1] (H,W)."""
        self.load()
        h, w = image.shape[:2]
        out = self._model(Image.fromarray(image),
                          detect_resolution=detect_resolution,
                          safe_steps=2, output_type="pil")
        edge = np.asarray(out.convert("L"), dtype=np.float32) / 255.0
        if edge.shape[:2] != (h, w):
            import cv2
            edge = cv2.resize(edge, (w, h), interpolation=cv2.INTER_LINEAR)
        return edge
