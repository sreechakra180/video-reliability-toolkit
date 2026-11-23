"""
Temporal signal intelligence feature extraction.
Computes frame interval distribution, timing irregularity, duplication ratio, and discontinuities.
"""
from typing import List
import numpy as np
import cv2
from app.signal_processing.models import TemporalSignalFeatures

def compute_temporal_features(
    frames: List[np.ndarray],
    timestamps: List[float],
    nominal_fps: float,
    observed_fps: float
) -> TemporalSignalFeatures:
    """
    Extract temporal features from decoded frames and exact observed timestamps.
    """
    n_frames = len(frames)
    if n_frames < 2 or len(timestamps) < 2:
        return TemporalSignalFeatures(
            observed_fps=float(observed_fps),
            nominal_fps=float(nominal_fps),
            fps_ratio=1.0,
            mean_interval_sec=1.0 / (nominal_fps if nominal_fps > 0 else 30.0),
            interval_variance_sec2=0.0,
            max_interval_gap_sec=0.0,
            duplication_ratio=0.0,
            frame_difference_mean=0.0,
            frame_difference_std=0.0,
            temporal_discontinuity_count=0
        )

    # 1. Inter-frame arrival times: Δt_i = t_{i+1} - t_i
    ts_array = np.array(timestamps, dtype=np.float64)
    intervals = np.diff(ts_array)
    intervals = np.clip(intervals, a_min=0.0, a_max=None)
    
    mean_interval = float(np.mean(intervals)) if len(intervals) > 0 else 0.0
    interval_variance = float(np.var(intervals)) if len(intervals) > 0 else 0.0
    max_gap = float(np.max(intervals)) if len(intervals) > 0 else 0.0
    
    median_interval = float(np.median(intervals)) if len(intervals) > 0 else (1.0 / nominal_fps if nominal_fps > 0 else 0.033)
    discontinuity_threshold = max(0.1, 2.0 * median_interval)
    discontinuities = int(np.sum(intervals > discontinuity_threshold))

    # 2. Frame Duplication Ratio & Frame Differences
    # Sample up to 100 consecutive pairs if video is very long
    duplication_count = 0
    diff_means = []
    
    step = max(1, (n_frames - 1) // 100)
    eval_indices = list(range(0, n_frames - 1, step))
    
    for i in eval_indices:
        f1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        f2 = cv2.cvtColor(frames[i+1], cv2.COLOR_BGR2GRAY)
        
        diff = cv2.absdiff(f1, f2)
        mse = float(np.mean(diff ** 2))
        diff_means.append(float(np.mean(diff)))
        
        # If Mean Squared Error is negligible, frames are duplicates
        if mse < 0.5:
            duplication_count += 1

    duplication_ratio = float(duplication_count / len(eval_indices)) if eval_indices else 0.0
    frame_diff_mean = float(np.mean(diff_means)) if diff_means else 0.0
    frame_diff_std = float(np.std(diff_means)) if diff_means else 0.0

    fps_ratio = float(observed_fps / nominal_fps) if nominal_fps > 0 else 1.0

    return TemporalSignalFeatures(
        observed_fps=round(observed_fps, 3),
        nominal_fps=round(nominal_fps, 3),
        fps_ratio=round(fps_ratio, 3),
        mean_interval_sec=round(mean_interval, 5),
        interval_variance_sec2=round(interval_variance, 6),
        max_interval_gap_sec=round(max_gap, 4),
        duplication_ratio=round(duplication_ratio, 4),
        frame_difference_mean=round(frame_diff_mean, 3),
        frame_difference_std=round(frame_diff_std, 3),
        temporal_discontinuity_count=discontinuities
    )
