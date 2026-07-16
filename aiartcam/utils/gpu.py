"""GPU / device yordamchilari.

8 GB VRAM cheklovi sababli asosiy siyosat: modellar NAVBAT bilan (bittalab)
yuklanadi, fp16'da ishlaydi, har bosqichdan keyin VRAM bo'shatiladi.
"""

from __future__ import annotations

import contextlib
import gc
from typing import Iterator

try:
    import torch
    _TORCH = True
except ImportError:  # torch bo'lmasa — faqat klassik (CPU) yo'l ishlaydi
    _TORCH = False


def torch_available() -> bool:
    return _TORCH


def cuda_available() -> bool:
    return _TORCH and torch.cuda.is_available()


def device() -> str:
    """Ishlatiladigan qurilma: 'cuda' yoki 'cpu'."""
    return "cuda" if cuda_available() else "cpu"


def gpu_name() -> str | None:
    if not cuda_available():
        return None
    return torch.cuda.get_device_name(0)


def free_vram() -> None:
    """VRAM va Python xotirasini bo'shatish (bosqichlar orasida chaqiriladi)."""
    gc.collect()
    if cuda_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def peak_vram_mb() -> float:
    """Shu paytgacha eng yuqori ajratilgan VRAM (MB). Benchmark uchun."""
    if not cuda_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def reset_peak_vram() -> None:
    if cuda_available():
        torch.cuda.reset_peak_memory_stats()


@contextlib.contextmanager
def inference(fp16: bool = True) -> Iterator[None]:
    """Inferens konteksti: grad o'chirilgan + (CUDA'da) fp16 autocast.

    Foydalanish:
        with inference():
            out = model(x)
    """
    if not _TORCH:
        yield
        return
    with torch.inference_mode():
        if fp16 and cuda_available():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                yield
        else:
            yield
