"""Pipeline va bosqich konfiguratsiyalari (typed dataclasses).

Har bosqich o'z config'iga ega. `PipelineConfig` ularni birlashtiradi va
qaysi bosqichlar yoqilganini boshqaradi. Barcha qiymatlar UI'dan sozlanadi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Ishchi ildiz (paketdan bir daraja yuqori)
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
OUTPUT_DIR = ROOT / "outputs"


@dataclass
class SegmentConfig:
    enabled: bool = True
    model: str = "u2net"        # "u2net" | "sam2"
    threshold: float = 0.5      # maska ostonasi
    feather: int = 2            # maska chetini yumshatish (px)


@dataclass
class NormalizeConfig:
    enabled: bool = True
    flat_sigma: int = 25        # flat-field fon bahosi
    deglare: bool = True        # yaltirash inpaint
    texture_suppress: str = "guided"  # "guided" | "bilateral" | "rtv" | "none"


@dataclass
class DepthConfig:
    enabled: bool = True
    gate_floor: float = 0.35    # tekstura joylari uchun saqlanadigan min og'irlik
    gate_scale: float = 3.0     # depth gradientini kuchaytirish
    gate_blur: int = 3          # gate'ni yumshatish (nozik chiziqlarni kesmaslik)


@dataclass
class EdgeConfig:
    enabled: bool = True
    model: str = "pidinet"      # "pidinet" | "dexined" | "hed" | "classical"
    detect_resolution: int = 1024  # deep-edge ichki aniqligi (panelda kattaroq yaxshi)
    hi: float = 0.40            # hysteresis yuqori ostona (edge ehtimoli)
    lo: float = 0.10            # hysteresis past ostona
    close_gaps: int = 1         # binarizatsiyadan keyin bo'shliq ulash
    min_area: int = 8           # mayda dog'larni tashlash (px)


@dataclass
class VectorizeConfig:
    engine: str = "centerline"  # "centerline" | "potrace"
    min_branch: int = 20        # qisqa shoxlarni tashlash (px)
    bridge_gap: float = 0.0     # uzuq chiziq uchlarini ulash masofasi (px, 0=off)
    bridge_angle: float = 75.0  # ulash uchun maksimal burchak farqi (daraja)
    simplify: float = 1.5       # Douglas-Peucker (px)
    straighten: float = 0.0     # to'g'rilash burchak-toleransi (daraja, 0=off; geometrik)
    smooth: float = 0.0         # B-spline silliqlash kuchi (0 = o'chirilgan)
    as_spline: bool = False     # DXF'ni SPLINE sifatida yozish
    target_width_mm: float = 0.0


@dataclass
class SuperResConfig:
    enabled: bool = False       # faqat past aniqlikda avtomatik yoqiladi
    min_short_side: int = 1200  # bundan kichik bo'lsa upscale
    scale: int = 2


@dataclass
class PipelineConfig:
    max_dim: int = 1800         # ishchi aniqlik cheklovi
    fp16: bool = True
    cache: bool = True          # bosqich natijalarini diskka keshlash
    superres: SuperResConfig = field(default_factory=SuperResConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    edges: EdgeConfig = field(default_factory=EdgeConfig)
    vectorize: VectorizeConfig = field(default_factory=VectorizeConfig)
