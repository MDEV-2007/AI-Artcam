from .classical import ClassicalEnhanceStage
from .s2_segment import SegmentStage
from .s3_normalize import NormalizeStage
from .s3b_depth import DepthStage
from .s4_edges import EdgeStage
from .s5_binarize import BinarizeStage
from .s6_vectorize import VectorizeStage

__all__ = ["ClassicalEnhanceStage", "SegmentStage", "NormalizeStage",
           "DepthStage", "EdgeStage", "BinarizeStage", "VectorizeStage"]
