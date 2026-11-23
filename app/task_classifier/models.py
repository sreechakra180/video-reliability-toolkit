"""
Task classifier models and explicit evidence requirements specification.
"""
from enum import Enum
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class TaskCategory(str, Enum):
    SCENE_UNDERSTANDING = "scene_understanding"
    OBJECT_IDENTIFICATION = "object_identification"
    SMALL_OBJECT_RECOGNITION = "small_object_recognition"
    OCR_TEXT_EXTRACTION = "ocr_text_extraction"
    TEMPORAL_EVENT_DETECTION = "temporal_event_detection"
    EVENT_COUNTING = "event_counting"
    ACTION_ORDERING = "action_ordering"
    ACTION_VERIFICATION = "action_verification"
    MOTION_UNDERSTANDING = "motion_understanding"
    AUDIOVISUAL_REASONING = "audiovisual_reasoning"

class TaskEvidenceRequirements(BaseModel):
    category: TaskCategory
    description: str
    min_resolution_height: int = Field(description="Minimum vertical resolution required to discern task evidence")
    min_laplacian_variance: float = Field(description="Minimum sharpness/focus required (blur threshold)")
    min_observed_fps: float = Field(description="Minimum temporal frame rate needed to capture state changes")
    max_duplication_ratio: float = Field(description="Maximum tolerated frame duplication before counting/ordering errors occur")
    max_interval_gap_sec: float = Field(description="Maximum allowable temporal gap before missing critical action")
    requires_audio: bool = Field(default=False, description="Whether audio stream is mandatory for task completion")

class TaskClassificationResult(BaseModel):
    query: str
    category: TaskCategory
    confidence: float
    is_manual_override: bool = False
    evidence_requirements: TaskEvidenceRequirements
    rationale: str
