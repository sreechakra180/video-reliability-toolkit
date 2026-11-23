"""
Synthetic video suite generator for reproducible signal intelligence validation and unit testing.
Generates deterministic test videos with known physical ground truth (clean, blurred, duplicate frames, low FPS, motion, text).
"""
import os
import sys
from pathlib import Path

# Ensure root directory is on PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from typing import Dict, Any, Tuple

from app.core.config import settings
from app.core.logging_config import logger

def create_synthetic_clock_video(
    output_path: str,
    fps: float = 30.0,
    duration_sec: float = 2.0,
    width: int = 640,
    height: int = 480,
    add_blur: bool = False,
    duplicate_ratio: float = 0.0,
    text_label: str = "TEST-PLATE-409"
) -> Dict[str, Any]:
    """
    Generate a deterministic synthetic test video containing:
    1. A rotating analog clock hand (precise temporal angle: theta = 360 * t / duration).
    2. A moving bouncing ball (known trajectory and bounce events).
    3. High-contrast text label (known ground-truth string).
    4. Optional controlled blur or frame duplication.
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    total_frames = int(round(fps * duration_sec))
    ball_x, ball_y = 50, 100
    vx, vy = 8, 6
    bounces = 0
    ground_truth_events = []

    last_frame = None

    for i in range(total_frames):
        t = i / fps

        # Check if this frame should duplicate the previous frame
        if duplicate_ratio > 0.0 and last_frame is not None and (np.random.RandomState(i).rand() < duplicate_ratio):
            writer.write(last_frame)
            continue

        frame = np.full((height, width, 3), 30, dtype=np.uint8)  # dark slate background

        # 1. Rotating clock hand
        center = (width // 2, height // 2)
        radius = min(width, height) // 3
        cv2.circle(frame, center, radius, (80, 80, 80), 2)
        
        angle_deg = (t / duration_sec) * 360.0
        angle_rad = np.radians(angle_deg - 90)
        hand_x = int(center[0] + (radius - 15) * np.cos(angle_rad))
        hand_y = int(center[1] + (radius - 15) * np.sin(angle_rad))
        cv2.line(frame, center, (hand_x, hand_y), (0, 200, 255), 4)
        cv2.circle(frame, center, 6, (0, 200, 255), -1)

        # 2. Bouncing ball with event recording
        ball_x += vx
        ball_y += vy

        if ball_x <= 30 or ball_x >= width - 30:
            vx = -vx
            bounces += 1
            ground_truth_events.append({"event": "bounce_x", "time_sec": round(t, 3), "bounce_num": bounces})
        if ball_y <= 30 or ball_y >= height - 100:
            vy = -vy
            bounces += 1
            ground_truth_events.append({"event": "bounce_y", "time_sec": round(t, 3), "bounce_num": bounces})

        cv2.circle(frame, (int(ball_x), int(ball_y)), 18, (0, 255, 100), -1)

        # 3. High-contrast verifiable text label
        cv2.rectangle(frame, (20, height - 70), (width - 20, height - 20), (20, 20, 20), -1)
        cv2.rectangle(frame, (20, height - 70), (width - 20, height - 20), (100, 100, 100), 1)
        cv2.putText(
            frame,
            f"STR: {text_label} | T={t:.2f}s | F={i}",
            (35, height - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # Apply controlled blur if requested
        if add_blur:
            frame = cv2.GaussianBlur(frame, (21, 21), 7.0)

        writer.write(frame)
        last_frame = frame.copy()

    writer.release()

    meta = {
        "filepath": str(out_file),
        "fps": fps,
        "duration_sec": duration_sec,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "text_label": text_label,
        "total_bounces": bounces,
        "events": ground_truth_events,
        "has_blur": add_blur,
        "duplicate_ratio": duplicate_ratio
    }

    return meta

def build_test_suite() -> Dict[str, str]:
    """Build a standard suite of synthetic test videos for automated testing."""
    test_dir = settings.DATASETS_DIR / "synthetic"
    test_dir.mkdir(parents=True, exist_ok=True)

    suite = {}
    
    # 1. Pristine clean video
    clean_p = str(test_dir / "clean_30fps.mp4")
    if not Path(clean_p).exists():
        create_synthetic_clock_video(clean_p, fps=30.0, duration_sec=2.0)
    suite["clean"] = clean_p

    # 2. Severe blur video
    blur_p = str(test_dir / "severe_blur.mp4")
    if not Path(blur_p).exists():
        create_synthetic_clock_video(blur_p, fps=30.0, duration_sec=2.0, add_blur=True)
    suite["blur"] = blur_p

    # 3. High frame duplication video
    dup_p = str(test_dir / "high_duplication.mp4")
    if not Path(dup_p).exists():
        create_synthetic_clock_video(dup_p, fps=30.0, duration_sec=2.0, duplicate_ratio=0.6)
    suite["duplicate"] = dup_p

    # 4. Low FPS video
    lowfps_p = str(test_dir / "low_fps_2.mp4")
    if not Path(lowfps_p).exists():
        create_synthetic_clock_video(lowfps_p, fps=2.0, duration_sec=2.0)
    suite["low_fps"] = lowfps_p

    logger.info(f"Synthetic test suite generated with {len(suite)} videos.")
    return suite

if __name__ == "__main__":
    build_test_suite()
