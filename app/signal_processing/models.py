"""
Pydantic data models for video signal intelligence features.
Every extracted feature has a defined calculation, documented meaning, and numerical output.
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

class TemporalSignalFeatures(BaseModel):
    observed_fps: float = Field(description="Actual decoded frames per second")
    nominal_fps: float = Field(description="Container header declared FPS")
    fps_ratio: float = Field(description="Ratio of observed FPS to nominal FPS")
    mean_interval_sec: float = Field(description="Mean inter-frame interval in seconds")
    interval_variance_sec2: float = Field(description="Variance of inter-frame delta times (timing irregularity)")
    max_interval_gap_sec: float = Field(description="Maximum gap between adjacent frames (dropped frame indicator)")
    duplication_ratio: float = Field(description="Fraction of consecutive frame pairs with MSE < 0.5")
    frame_difference_mean: float = Field(description="Mean pixel-level absolute difference across consecutive frames")
    frame_difference_std: float = Field(description="Standard deviation of pixel-level differences")
    temporal_discontinuity_count: int = Field(description="Count of temporal gaps exceeding 2x the median interval")

class SpatialSignalFeatures(BaseModel):
    width: int = Field(description="Frame width in pixels")
    height: int = Field(description="Frame height in pixels")
    total_pixels: int = Field(description="Total pixel count per frame (width * height)")
    laplacian_variance: float = Field(description="Variance of the Laplacian operator (blur estimator)")
    sharpness_gradient_mean: float = Field(description="Mean magnitude of Sobel spatial gradients")
    brightness_mean: float = Field(description="Mean luminance (0-255)")
    brightness_std: float = Field(description="Standard deviation of luminance (0-255)")
    contrast_michelson: float = Field(description="Michelson contrast: (I_max - I_min) / (I_max + I_min)")
    noise_variance: float = Field(description="Estimated high-frequency noise variance via median filter residual")
    compression_blockiness: float = Field(description="Ratio of 8x8 block boundary gradient discontinuities to internal gradients")
    underexposed_ratio: float = Field(description="Fraction of pixels with luminance < 10")
    overexposed_ratio: float = Field(description="Fraction of pixels with luminance > 245")

class MotionSignalFeatures(BaseModel):
    flow_magnitude_mean: float = Field(description="Mean magnitude of dense optical flow vectors (pixels/frame)")
    flow_magnitude_max: float = Field(description="Maximum magnitude of dense optical flow vectors")
    flow_direction_variance: float = Field(description="Variance of flow vector angles (motion consistency indicator)")
    camera_motion_score: float = Field(description="Indicator of dominant global camera movement (median flow magnitude)")
    motion_blur_indicator: float = Field(description="Ratio of directional blur along the dominant motion vector to perpendicular blur")

class AudioSignalFeatures(BaseModel):
    has_audio: bool = Field(description="Whether audio stream exists")
    video_duration_sec: float = Field(description="Observed video track duration")
    audio_duration_sec: Optional[float] = Field(None, description="Observed audio track duration")
    duration_offset_sec: Optional[float] = Field(None, description="Absolute difference between video and audio track durations")
    silence_ratio: Optional[float] = Field(None, description="Fraction of audio signal with RMS below silence threshold")

class SignalIntelligenceReport(BaseModel):
    video_id: str
    filepath: str
    temporal: TemporalSignalFeatures
    spatial: SpatialSignalFeatures
    motion: MotionSignalFeatures
    audio: AudioSignalFeatures
    diagnostic_risk_score: float = Field(
        description="Heuristic baseline risk score [0, 1] derived from rule-based thresholds. 0=pristine, 1=severely degraded."
    )
    risk_tier: str = Field(description="Risk categorization: 'Low', 'Moderate', 'High', 'Critical'")
    detected_flaws: List[str] = Field(description="Human-readable list of specific detected signal deficiencies")
