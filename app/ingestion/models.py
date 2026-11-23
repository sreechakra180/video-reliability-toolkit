"""
Pydantic data models for video ingestion.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class VideoStreamMetadata(BaseModel):
    codec: str
    width: int
    height: int
    nominal_fps: float
    total_frames: int
    duration_sec: float
    pixel_format: Optional[str] = None
    bitrate_kbps: Optional[float] = None

class AudioStreamMetadata(BaseModel):
    codec: str
    sample_rate: int
    channels: int
    duration_sec: float
    bitrate_kbps: Optional[float] = None

class VideoMetadata(BaseModel):
    filepath: str
    filename: str
    filesize_bytes: int
    container_format: str
    duration_sec: float
    nominal_fps: float
    observed_fps: float
    fps_discrepancy_ratio: float = Field(
        description="Ratio between observed FPS and nominal FPS (observed / nominal)"
    )
    total_frames_decoded: int
    width: int
    height: int
    video_stream: VideoStreamMetadata
    audio_stream: Optional[AudioStreamMetadata] = None
    has_audio: bool = False
    is_variable_frame_rate: bool = False
    is_corrupted: bool = False
    corruption_reason: Optional[str] = None

class FrameData(BaseModel):
    frame_index: int
    timestamp_sec: float
    width: int
    height: int

class FrameExtractionResult(BaseModel):
    total_extracted: int
    duration_sec: float
    observed_fps: float
    timestamps: List[float]
    frame_indices: List[int]
    audio_path: Optional[str] = None
