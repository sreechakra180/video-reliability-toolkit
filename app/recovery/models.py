"""
Data models for recovery actions and routing decisions.
"""
from enum import Enum
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field

class RecoveryActionType(str, Enum):
    DIRECT_INFERENCE = "direct_inference"
    DENSE_RESAMPLING = "dense_resampling"
    HIGHRES_CROP = "highres_crop"
    CONSERVATIVE_DENOISE = "conservative_denoise"
    CONSERVATIVE_DEBLUR = "conservative_deblur"
    MODEL_ROUTING = "model_routing"
    ABSTENTION = "abstention"

class RecoveryDecision(BaseModel):
    selected_action: RecoveryActionType
    rationale: str
    predicted_reliability_before: float
    expected_reliability_after: float
    cost_penalty_multiplier: float
    suggested_model: str
    suggested_sampling_fps: float
    suggested_crop_box: Optional[List[int]] = None  # [x, y, w, h]
    is_restored_evidence: bool = Field(
        default=False,
        description="Whether processed video contains restored or filtered frames (distinguishing from original evidence)"
    )
    abstention_report: Optional[str] = None
