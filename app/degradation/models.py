"""
Data models for the Controlled Video Degradation Laboratory.
"""
from typing import Dict, Any, Optional, List
from enum import Enum
from pydantic import BaseModel, Field

class DegradationType(str, Enum):
    FPS_REDUCTION = "fps_reduction"
    FRAME_DROPPING_RANDOM = "frame_dropping_random"
    FRAME_DROPPING_BURST = "frame_dropping_burst"
    FRAME_DUPLICATION = "frame_duplication"
    TIMESTAMP_JITTER = "timestamp_jitter"
    MOTION_BLUR = "motion_blur"
    GAUSSIAN_BLUR = "gaussian_blur"
    COMPRESSION = "compression"
    DOWNSCALING = "downscaling"
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    GAUSSIAN_NOISE = "gaussian_noise"
    CAMERA_SHAKE = "camera_shake"
    AUDIO_OFFSET = "audio_offset"

class DegradationConfig(BaseModel):
    transformation_type: DegradationType
    severity: float = Field(default=0.5, ge=0.0, le=1.0, description="Normalized severity parameter [0.0, 1.0]")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Concrete transformation parameters")
    seed: int = Field(default=42, description="Random seed for deterministic reproducibility")

class DegradationResult(BaseModel):
    original_video_id: str
    original_filepath: str
    degraded_video_id: str
    degraded_filepath: str
    transformation_type: str
    severity: float
    parameters: Dict[str, Any]
    seed: int
    is_evidence_observable: bool = Field(
        default=True,
        description="Whether target event evidence is physically observable in degraded video or was destroyed"
    )
    unobservable_reason: Optional[str] = None
    output_fps: float
    output_frames: int
