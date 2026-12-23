

"""
Feature vector builder for task-conditioned reliability prediction.
Constructs X = [video_signal_features, task_features, model_features, affordance_mismatch_features].
"""
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from app.signal_processing.models import SignalIntelligenceReport
from app.task_classifier.models import TaskCategory, TaskEvidenceRequirements

TASK_CATEGORIES_ORDER = [
    TaskCategory.SCENE_UNDERSTANDING,
    TaskCategory.OBJECT_IDENTIFICATION,
    TaskCategory.SMALL_OBJECT_RECOGNITION,
    TaskCategory.OCR_TEXT_EXTRACTION,
    TaskCategory.TEMPORAL_EVENT_DETECTION,
    TaskCategory.EVENT_COUNTING,
    TaskCategory.ACTION_ORDERING,
    TaskCategory.ACTION_VERIFICATION,
    TaskCategory.MOTION_UNDERSTANDING,
    TaskCategory.AUDIOVISUAL_REASONING
]

FEATURE_NAMES = [
    # Video Signal - Temporal
    "v_observed_fps", "v_fps_ratio", "v_interval_variance", "v_max_interval_gap",
    "v_duplication_ratio", "v_frame_diff_mean", "v_discontinuities",
    # Video Signal - Spatial
    "v_height", "v_width", "v_laplacian_var", "v_sharpness", "v_brightness_mean",
    "v_brightness_std", "v_contrast", "v_noise_var", "v_blockiness",
    "v_underexposed", "v_overexposed",
    # Video Signal - Motion
    "v_flow_mag_mean", "v_flow_mag_max", "v_flow_dir_var", "v_camera_motion", "v_motion_blur",
    # Video Signal - Audio
    "v_has_audio", "v_duration_offset", "v_silence_ratio",
    # Task Category One-Hot (10 dims)
    *[f"t_cat_{cat.value}" for cat in TASK_CATEGORIES_ORDER],
    # Task Requirements
    "t_req_min_height", "t_req_min_laplacian", "t_req_min_fps",
    "t_req_max_duplication", "t_req_max_gap", "t_req_requires_audio",
    # Affordance Mismatch Features (Task vs Signal Margin)
    "mismatch_fps_margin",
    "mismatch_sharpness_margin",
    "mismatch_duplication_excess",
    "mismatch_resolution_margin",
    "mismatch_audio_violation",
    # Model Profile
    "m_model_tier", "m_max_frames"
]

def build_feature_vector(
    signal: SignalIntelligenceReport,
    task_reqs: TaskEvidenceRequirements,
    model_name: str = "mock-videollm-v1",
    max_frames: int = 16
) -> np.ndarray:
    """
    Extract a deterministic, normalized 1D numerical feature vector X in R^D.
    """
    temp = signal.temporal
    spat = signal.spatial
    mot = signal.motion
    aud = signal.audio

    # Signal vector
    v_feats = [
        float(temp.observed_fps),
        float(temp.fps_ratio),
        float(temp.interval_variance_sec2),
        float(temp.max_interval_gap_sec),
        float(temp.duplication_ratio),
        float(temp.frame_difference_mean),
        float(temp.temporal_discontinuity_count),
        float(spat.height),
        float(spat.width),
        float(spat.laplacian_variance),
        float(spat.sharpness_gradient_mean),
        float(spat.brightness_mean),
        float(spat.brightness_std),
        float(spat.contrast_michelson),
        float(spat.noise_variance),
        float(spat.compression_blockiness),
        float(spat.underexposed_ratio),
        float(spat.overexposed_ratio),
        float(mot.flow_magnitude_mean),
        float(mot.flow_magnitude_max),
        float(mot.flow_direction_variance),
        float(mot.camera_motion_score),
        float(mot.motion_blur_indicator),
        1.0 if aud.has_audio else 0.0,
        float(aud.duration_offset_sec or 0.0),
        float(aud.silence_ratio or 0.0)
    ]

    # Task One-Hot (10 dims)
    t_onehot = [1.0 if task_reqs.category == cat else 0.0 for cat in TASK_CATEGORIES_ORDER]

    # Task Requirements
    t_req_feats = [
        float(task_reqs.min_resolution_height),
        float(task_reqs.min_laplacian_variance),
        float(task_reqs.min_observed_fps),
        float(task_reqs.max_duplication_ratio),
        float(task_reqs.max_interval_gap_sec),
        1.0 if task_reqs.requires_audio else 0.0
    ]

    # Task-Signal Affordance Mismatch Features
    # Positive margin means signal exceeds minimum requirement (healthy)
    fps_margin = float(temp.observed_fps - task_reqs.min_observed_fps)
    sharpness_margin = float(spat.laplacian_variance - task_reqs.min_laplacian_variance)
    # Excess duplication above tolerance (positive means defective)
    dup_excess = float(max(0.0, temp.duplication_ratio - task_reqs.max_duplication_ratio))
    res_margin = float(spat.height - task_reqs.min_resolution_height)
    audio_violation = 1.0 if (task_reqs.requires_audio and not aud.has_audio) else 0.0

    mismatch_feats = [
        fps_margin,
        sharpness_margin,
        dup_excess,
        res_margin,
        audio_violation
    ]

    # Model Features
    tier = 1.0
    if "flash" in model_name.lower():
        tier = 2.0
    elif "pro" in model_name.lower() or "4o" in model_name.lower():
        tier = 3.0

    m_feats = [tier, float(max_frames)]

    full_vector = np.array(v_feats + t_onehot + t_req_feats + mismatch_feats + m_feats, dtype=np.float32)
    return full_vector
