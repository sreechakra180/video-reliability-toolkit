"""
Frame and audio extraction pipeline with exact observed timestamp tracking.
"""
import os
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import cv2

from app.core.config import get_ffmpeg_path, settings
from app.core.logging_config import logger
from app.ingestion.models import FrameExtractionResult

def extract_frames(
    filepath: str,
    max_frames: Optional[int] = None,
    target_fps: Optional[float] = None
) -> Tuple[List[np.ndarray], List[float], FrameExtractionResult]:
    """
    Extract decoded frames as numpy BGR arrays with exact observed timestamps.
    
    Returns:
        frames: List of BGR numpy arrays (H, W, 3)
        timestamps: List of timestamp floats in seconds
        extraction_result: FrameExtractionResult summary
    """
    path = Path(filepath).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {filepath}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for frame extraction: {filepath}")

    nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    step = 1
    if target_fps and target_fps > 0 and nominal_fps > target_fps:
        step = max(1, int(round(nominal_fps / target_fps)))

    frames: List[np.ndarray] = []
    timestamps: List[float] = []
    frame_indices: List[int] = []

    curr_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if curr_idx % step == 0:
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            sec = msec / 1000.0 if msec >= 0 else curr_idx / nominal_fps
            frames.append(frame)
            timestamps.append(round(sec, 4))
            frame_indices.append(curr_idx)

            if max_frames and len(frames) >= max_frames:
                break

        curr_idx += 1

    cap.release()

    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else (curr_idx / nominal_fps if nominal_fps > 0 else 1.0)
    observed_fps = len(frames) / duration if duration > 0 else float(len(frames))

    result = FrameExtractionResult(
        total_extracted=len(frames),
        duration_sec=round(duration, 3),
        observed_fps=round(observed_fps, 3),
        timestamps=timestamps,
        frame_indices=frame_indices,
        audio_path=None
    )

    return frames, timestamps, result

def extract_audio(filepath: str, output_path: Optional[str] = None) -> Optional[str]:
    """
    Extract audio track to WAV format using FFmpeg.
    Returns path to extracted WAV file, or None if no audio exists.
    """
    path = Path(filepath).resolve()
    ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        logger.warning("FFmpeg binary not available for audio extraction.")
        return None

    if output_path is None:
        out_dir = settings.TEMP_DIR / "audio"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / f"{path.stem}_audio.wav")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        output_path
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode == 0 and Path(output_path).exists() and Path(output_path).stat().st_size > 0:
            return output_path
    except Exception as e:
        logger.warning(f"Audio extraction failed: {e}")
    return None
