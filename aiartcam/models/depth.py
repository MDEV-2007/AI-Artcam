"""Depth Anything V2 — monokular chuqurlik (torch / CUDA).

O'yma = geometriya (chuqurlik o'zgaradi); yog'och tolasi/soya = tekis
(chuqurlik ~ o'zgarmas). Shu bois chuqurlik xaritasi haqiqiy o'yiqni tekis
teksturadan FIZIK ajratishga imkon beradi — bu edge xaritasini "darvoza"laydi.

Backend: HuggingFace transformers (`AutoModelForDepthEstimation`).
Model: depth-anything/Depth-Anything-V2-Small-hf (~100 MB, vit-small).
"""

from __future__ import annotations

import numpy as np

from .base import ModelRunner

HF_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthRunner(ModelRunner):
    name = "depth_anything_v2"

    def _build(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._proc = AutoImageProcessor.from_pretrained(HF_MODEL)
        model = AutoModelForDepthEstimation.from_pretrained(HF_MODEL)
        try:
            model = model.to(self.device)
        except Exception:
            pass
        return model.eval()

    def infer(self, image: np.ndarray, **kw) -> np.ndarray:
        """RGB uint8 (H,W,3) → chuqurlik xaritasi float32 [0,1] (H,W).

        [0,1]: 1 = yaqin (baland), 0 = uzoq (chuqur). Nisbiy chuqurlik.
        """
        import torch
        from PIL import Image

        self.load()
        h, w = image.shape[:2]
        inputs = self._proc(images=Image.fromarray(image), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            depth = self._model(**inputs).predicted_depth  # (1,H',W') yoki (H',W')
        if depth.ndim == 2:
            depth = depth[None]
        depth = torch.nn.functional.interpolate(
            depth[:, None].float(), size=(h, w), mode="bicubic", align_corners=False
        )[0, 0]
        d = depth.detach().cpu().numpy()
        d = (d - d.min()) / (d.max() - d.min() + 1e-8)
        return d.astype(np.float32)
