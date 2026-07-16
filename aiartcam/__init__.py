"""AI ArtCAM — model-asosli photo→vector inferens yadrosi.

Module 1: skelet (config, GPU utils, model baza, orkestrator, klassik fallback).
Keyingi modullar AI bosqichlarini qo'shadi (segment, edge, normalize, ...).
"""

from .config import PipelineConfig
from .pipeline import Context, Pipeline, Stage

__all__ = ["PipelineConfig", "Pipeline", "Context", "Stage"]
__version__ = "0.1.0"
