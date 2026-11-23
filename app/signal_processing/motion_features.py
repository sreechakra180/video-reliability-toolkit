"""
Motion signal intelligence feature extraction via dense optical flow.
Computes motion magnitude, direction variance, camera motion indicators, and motion blur indicators.
"""
from typing import List
import numpy as np
import cv2
from app.signal_processing.models import MotionSignalFeatures

def compute_motion_features(frames: List[np.ndarray]) -> MotionSignalFeatures:
    """
    Compute motion dynamics and optical flow features across video frames.
    Resizes frames to standard analysis resolution (320x240) for fast, robust evaluation.
    """
    n_frames = len(frames)
    if n_frames < 2:
        return MotionSignalFeatures(
            flow_magnitude_mean=0.0,
            flow_magnitude_max=0.0,
            flow_direction_variance=0.0,
            camera_motion_score=0.0,
            motion_blur_indicator=0.0
        )

    # Sample up to 8 consecutive pairs for rapid, robust flow analysis
    step = max(1, (n_frames - 1) // 8)
    sample_pairs = [(i, i + 1) for i in range(0, n_frames - 1, step)]

    flow_mags = []
    max_mags = []
    dir_vars = []
    global_medians = []
    blur_ratios = []

    target_w, target_h = 320, 240

    for idx1, idx2 in sample_pairs:
        f1_bgr = cv2.resize(frames[idx1], (target_w, target_h))
        f2_bgr = cv2.resize(frames[idx2], (target_w, target_h))

        g1 = cv2.cvtColor(f1_bgr, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(f2_bgr, cv2.COLOR_BGR2GRAY)

        # Dense Optical Flow via Farneback algorithm
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        u = flow[..., 0]
        v = flow[..., 1]
        mag, ang = cv2.cartToPolar(u, v)

        mean_mag = float(np.mean(mag))
        max_mag = float(np.max(mag))
        flow_mags.append(mean_mag)
        max_mags.append(max_mag)

        # Directional entropy/variance across pixels with non-trivial motion
        moving_mask = mag > 0.5
        if np.sum(moving_mask) > 100:
            angles = ang[moving_mask]
            dir_vars.append(float(np.var(angles)))
        else:
            dir_vars.append(0.0)

        # Global dominant motion (median vector magnitude)
        global_medians.append(float(np.median(mag)))

        # Motion blur indicator: ratio of gradient energy parallel vs perpendicular to dominant motion
        if mean_mag > 1.0:
            mean_u = float(np.mean(u))
            mean_v = float(np.mean(v))
            theta = np.arctan2(mean_v, mean_u)
            
            # Gradients in gray frame
            gx = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
            
            grad_parallel = np.abs(gx * np.cos(theta) + gy * np.sin(theta))
            grad_perp = np.abs(-gx * np.sin(theta) + gy * np.cos(theta))
            
            p_mean = float(np.mean(grad_parallel))
            perp_mean = float(np.mean(grad_perp))
            
            # Motion blur smothers gradients parallel to motion direction
            ratio = (perp_mean + 1e-4) / (p_mean + 1e-4)
            blur_ratios.append(float(ratio))
        else:
            blur_ratios.append(1.0)

    return MotionSignalFeatures(
        flow_magnitude_mean=round(float(np.mean(flow_mags)), 3) if flow_mags else 0.0,
        flow_magnitude_max=round(float(np.max(max_mags)), 3) if max_mags else 0.0,
        flow_direction_variance=round(float(np.mean(dir_vars)), 4) if dir_vars else 0.0,
        camera_motion_score=round(float(np.mean(global_medians)), 3) if global_medians else 0.0,
        motion_blur_indicator=round(float(np.mean(blur_ratios)), 3) if blur_ratios else 1.0
    )
