"""Model yuklovchilar uchun umumiy interfeys.

Har bir AI model (U²-Net, PiDiNet, SAM2, ...) `ModelRunner`ni meros oladi.
Siyosat: kerak bo'lganda lazy-load, ishlatilgach `free()` bilan VRAM bo'shatish.
Bu 8 GB cheklovida modellarni navbat bilan ishlatishni ta'minlaydi.
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import gpu


class ModelRunner(abc.ABC):
    """AI model bo'lagi uchun abstrakt baza.

    Hayot sikli:
        r = SomeRunner(weights_path)
        r.load()                 # yoki birinchi infer() avtomatik chaqiradi
        out = r.infer(image)
        r.free()                 # VRAM bo'shatadi
    """

    name: str = "model"

    def __init__(self, weights: str | Path | None = None, fp16: bool = True):
        self.weights = Path(weights) if weights else None
        self.fp16 = fp16
        self.device = gpu.device()
        self._model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @abc.abstractmethod
    def _build(self) -> Any:
        """Model obyektini yaratib, vaznlarni yuklab, qurilmaga ko'chiradi."""

    @abc.abstractmethod
    def infer(self, image: np.ndarray, **kw) -> np.ndarray:
        """Bitta RGB rasm (H,W,3 uint8) → natija massiv. Kerak bo'lsa load() chaqiradi."""

    def load(self) -> None:
        if self._model is None:
            if self.weights and not self.weights.exists():
                raise FileNotFoundError(
                    f"[{self.name}] vazn fayli topilmadi: {self.weights}. "
                    f"Avval modelni yuklab oling.")
            self._model = self._build()

    def free(self) -> None:
        """Modelni xotiradan chiqarib, VRAM bo'shatadi."""
        self._model = None
        gpu.free_vram()

    def __enter__(self) -> "ModelRunner":
        self.load()
        return self

    def __exit__(self, *exc) -> None:
        self.free()
