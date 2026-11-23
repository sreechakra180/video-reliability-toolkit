"""
Unified Signal Intelligence Extraction Engine.
Coordinates temporal, spatial, motion, and audio feature extraction pipelines.
Computes transparent rule-based diagnostic risk scores and detects physical flaws.
"""
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np

from app.ingestion.models import VideoMetadata
from app.ingestion.video_metadata import extract_video_metadata
from app.ingestion.frame_extractor import extract_frames, extract_audio
from app.signal_processing.models import (
    SignalIntelligenceReport,
    TemporalSignalFeatures,
    SpatialSignalFeatures,
    MotionSignalFeatures,
    AudioSignalFeatures
)
from app.signal_processing.temporal_features import compute_temporal_features
from app.signal_processing.spatial_features import compute_spatial_features
from app.signal_processing.motion_features import compute_motion_features
from app.signal_processing.audio_features import compute_audio_features
from app.core.logging_config import logger

_SIGNAL_CACHE = {}

def compute_heuristic_diagnostic_risk(
    temporal: TemporalSignalFeatures,
    spatial: SpatialSignalFeatures,
    motion: MotionSignalFeatures
) -> Tuple[float, str, List[str]]:
    """
    Compute a transparent, rule-based baseline diagnostic risk score [0, 1].
    Identifies specific physical signal flaws with human-readable explanations.
    0.0 = pristine signal, 1.0 = critically degraded signal.
    """
    flaws = []
    penalties = []

    # 1. Temporal Flaws
    if temporal.observed_fps < 5.0:
        penalties.append(0.35)
        flaws.append(f"Critically low observed frame rate ({temporal.observed_fps:.1f} FPS < 5.0). High risk of missing temporal transitions.")
    elif temporal.observed_fps < 12.0:
        penalties.append(0.15)
        flaws.append(f"Sub-optimal frame rate ({temporal.observed_fps:.1f} FPS < 12.0).")

    if temporal.duplication_ratio > 0.40:
        penalties.append(0.30)
        flaws.append(f"Severe frame duplication ({temporal.duplication_ratio*100:.1f}% repeated frames). High risk of hallucinated counting.")
    elif temporal.duplication_ratio > 0.15:
        penalties.append(0.10)
        flaws.append(f"Moderate frame duplication ({temporal.duplication_ratio*100:.1f}%).")

    if temporal.temporal_discontinuity_count > 2:
        penalties.append(0.20)
        flaws.append(f"Detected {temporal.temporal_discontinuity_count} temporal gaps/dropped-frame bursts.")

    # 2. Spatial Flaws
    if spatial.laplacian_variance < 30.0:
        penalties.append(0.30)
        flaws.append(f"Severe spatial blur (Laplacian variance {spatial.laplacian_variance:.1f} < 30.0). High risk of text/small object recognition failure.")
    elif spatial.laplacian_variance < 80.0:
        penalties.append(0.12)
        flaws.append(f"Moderate spatial blur (Laplacian variance {spatial.laplacian_variance:.1f} < 80.0).")

    if spatial.noise_variance > 50.0:
        penalties.append(0.20)
        flaws.append(f"High spatial noise variance ({spatial.noise_variance:.1f}).")

    if spatial.underexposed_ratio > 0.35:
        penalties.append(0.25)
        flaws.append(f"Severe underexposure ({spatial.underexposed_ratio*100:.1f}% pixels near black).")
    elif spatial.overexposed_ratio > 0.35:
        penalties.append(0.25)
        flaws.append(f"Severe overexposure ({spatial.overexposed_ratio*100:.1f}% pixels blown out).")

    if spatial.compression_blockiness > 1.6:
        penalties.append(0.18)
        flaws.append(f"Heavy compression blocking artifacts (blockiness index {spatial.compression_blockiness:.2f}).")

    # 3. Motion Flaws
    if motion.motion_blur_indicator > 3.0:
        penalties.append(0.15)
        flaws.append(f"Directional motion blur detected (ratio {motion.motion_blur_indicator:.1f}).")

    # Aggregate bounded score
    raw_risk = float(np.sum(penalties))
    bounded_risk = float(min(1.0, max(0.0, raw_risk)))

    # Categorize Risk Tier
    if bounded_risk < 0.20:
        tier = "Low"
    elif bounded_risk < 0.45:
        tier = "Moderate"
    elif bounded_risk < 0.70:
        tier = "High"
    else:
        tier = "Critical"

    if not flaws:
        flaws.append("Signal integrity is within standard tolerances. No severe physical degradations detected.")

    return round(bounded_risk, 3), tier, flaws

def analyze_video_signal(
    filepath: str,
    metadata: Optional[VideoMetadata] = None,
    max_frames: int = 150
) -> SignalIntelligenceReport:
    """
    Execute full signal intelligence extraction on a video file.
    """
    path = Path(filepath).resolve()
    cache_key = f"{str(path)}_{path.stat().st_mtime if path.exists() else 0}_{max_frames}"
    if cache_key in _SIGNAL_CACHE:
        return _SIGNAL_CACHE[cache_key]

    if metadata is None:
        metadata = extract_video_metadata(str(path))

    frames, timestamps, _ = extract_frames(str(path), max_frames=max_frames)

    # 1. Temporal features
    temporal = compute_temporal_features(
        frames=frames,
        timestamps=timestamps,
        nominal_fps=metadata.nominal_fps,
        observed_fps=metadata.observed_fps
    )

    # 2. Spatial features
    spatial = compute_spatial_features(frames=frames)

    # 3. Motion features
    motion = compute_motion_features(frames=frames)

    # 4. Audio features
    audio_wav = None
    if metadata.has_audio:
        try:
            audio_wav = extract_audio(str(path))
        except Exception as e:
            logger.warning(f"Audio extraction skipped: {e}")
            
    audio = compute_audio_features(
        has_audio=metadata.has_audio,
        video_duration=metadata.duration_sec,
        audio_wav_path=audio_wav
    )

    # 5. Diagnostic risk score and flaws
    risk_score, risk_tier, flaws = compute_heuristic_diagnostic_risk(
        temporal=temporal,
        spatial=spatial,
        motion=motion
    )

    report = SignalIntelligenceReport(
        video_id=metadata.filename,
        filepath=str(path),
        temporal=temporal,
        spatial=spatial,
        motion=motion,
        audio=audio,
        diagnostic_risk_score=risk_score,
        risk_tier=risk_tier,
        detected_flaws=flaws
    )

    _SIGNAL_CACHE[cache_key] = report
    return report
