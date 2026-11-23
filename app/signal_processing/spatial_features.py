"""
Spatial signal intelligence feature extraction.
Computes blur (Laplacian variance), contrast, brightness statistics, noise, and compression blockiness.
"""
from typing import List
import numpy as np
import cv2
from app.signal_processing.models import SpatialSignalFeatures

def compute_blockiness_metric(gray_frame: np.ndarray) -> float:
    """
    Compute blockiness metric reflecting 8x8 DCT/H.264 compression boundaries.
    Ratio of vertical/horizontal gradient energy at x,y % 8 == 0 versus other coordinates.
    """
    h, w = gray_frame.shape
    if h < 16 or w < 16:
        return 0.0

    # Horizontal boundary difference at column multiples of 8
    diff_h = np.abs(gray_frame[:, 1:] - gray_frame[:, :-1]).astype(np.float32)
    boundary_cols = np.arange(7, w - 1, 8)
    non_boundary_cols = np.setdiff1d(np.arange(w - 1), boundary_cols)

    if len(boundary_cols) == 0 or len(non_boundary_cols) == 0:
        return 0.0

    b_mean = float(np.mean(diff_h[:, boundary_cols]))
    nb_mean = float(np.mean(diff_h[:, non_boundary_cols]))

    if nb_mean < 1e-4:
        return 0.0

    # Blockiness ratio (ratio of boundary jump to natural scene jump)
    return float(max(0.0, b_mean / (nb_mean + 1e-5)))

def compute_spatial_features(frames: List[np.ndarray]) -> SpatialSignalFeatures:
    """
    Compute spatial image quality and artifact features across video frames.
    """
    if not frames:
        return SpatialSignalFeatures(
            width=0, height=0, total_pixels=0,
            laplacian_variance=0.0, sharpness_gradient_mean=0.0,
            brightness_mean=0.0, brightness_std=0.0,
            contrast_michelson=0.0, noise_variance=0.0,
            compression_blockiness=0.0, underexposed_ratio=0.0,
            overexposed_ratio=0.0
        )

    h, w = frames[0].shape[:2]
    total_pixels = h * w

    # Sample up to 30 frames evenly to compute robust average
    n_frames = len(frames)
    step = max(1, n_frames // 30)
    sample_indices = list(range(0, n_frames, step))

    lap_vars = []
    sharpness_vals = []
    bright_means = []
    bright_stds = []
    contrasts = []
    noise_vars = []
    block_scores = []
    underexposed_vals = []
    overexposed_vals = []

    for idx in sample_indices:
        bgr = frames[idx]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # 1. Laplacian Focus / Blur Variance
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_vars.append(float(lap.var()))

        # 2. Sharpness via Sobel Gradient Magnitude
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)
        sharpness_vals.append(float(np.mean(grad_mag)))

        # 3. Brightness & Exposure Statistics
        bright_means.append(float(np.mean(gray)))
        bright_stds.append(float(np.std(gray)))
        underexposed_vals.append(float(np.mean(gray < 10)))
        overexposed_vals.append(float(np.mean(gray > 245)))

        # 4. Michelson Dynamic Range Contrast
        i_min = float(np.min(gray))
        i_max = float(np.max(gray))
        c_m = (i_max - i_min) / (i_max + i_min + 1e-5)
        contrasts.append(float(c_m))

        # 5. Spatial Noise Estimation (Residual via Median Filter)
        denoised = cv2.medianBlur(gray, 3)
        noise_residual = gray.astype(np.float32) - denoised.astype(np.float32)
        noise_vars.append(float(np.var(noise_residual)))

        # 6. Compression Blockiness
        block_scores.append(compute_blockiness_metric(gray))

    return SpatialSignalFeatures(
        width=w,
        height=h,
        total_pixels=total_pixels,
        laplacian_variance=round(float(np.mean(lap_vars)), 3),
        sharpness_gradient_mean=round(float(np.mean(sharpness_vals)), 3),
        brightness_mean=round(float(np.mean(bright_means)), 2),
        brightness_std=round(float(np.mean(bright_stds)), 2),
        contrast_michelson=round(float(np.mean(contrasts)), 4),
        noise_variance=round(float(np.mean(noise_vars)), 4),
        compression_blockiness=round(float(np.mean(block_scores)), 4),
        underexposed_ratio=round(float(np.mean(underexposed_vals)), 4),
        overexposed_ratio=round(float(np.mean(overexposed_vals)), 4)
    )
