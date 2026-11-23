"""
Video metadata extraction and container inspection using FFprobe/FFmpeg and OpenCV.
"""
import os
import json
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import cv2

from app.core.config import get_ffmpeg_path, get_ffprobe_path
from app.core.logging_config import logger
from app.ingestion.models import VideoMetadata, VideoStreamMetadata, AudioStreamMetadata

VALID_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

class VideoCorruptionError(Exception):
    """Raised when a video file is corrupted, unreadable, or missing critical streams."""
    pass

def probe_with_ffprobe(filepath: str) -> Optional[Dict[str, Any]]:
    """Probe video streams and container metadata via ffprobe."""
    ffprobe_bin = get_ffprobe_path()
    if not ffprobe_bin:
        return None
        
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        filepath
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout:
            return json.loads(res.stdout)
    except Exception as e:
        logger.warning(f"FFprobe execution failed: {e}")
    return None

def extract_video_metadata(filepath: str) -> VideoMetadata:
    """
    Extract comprehensive container, stream, and temporal metadata.
    Never assumes nominal FPS is the actual frame rate.
    """
    path = Path(filepath).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {filepath}")
        
    ext = path.suffix.lower()
    if ext not in VALID_EXTENSIONS:
        raise VideoCorruptionError(f"Unsupported video format '{ext}'. Must be one of {VALID_EXTENSIONS}")
        
    filesize = path.stat().st_size
    if filesize == 0:
        raise VideoCorruptionError("File is empty (0 bytes).")

    # 1. Probe with OpenCV first as a baseline decoder verification
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoCorruptionError("Failed to open video container. Stream is corrupted or codec missing.")
        
    cv_nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cv_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    
    if width <= 0 or height <= 0:
        cap.release()
        raise VideoCorruptionError("Video has invalid spatial dimensions (width or height <= 0).")
        
    # Accurately compute observed frames by decoding sequentially or sampling
    # For short to moderate videos, count actual decodable frames
    decoded_count = 0
    first_pts = None
    last_pts = None
    timestamps = []
    
    # Read frames to verify actual decodability
    # If video is very long (> 1800 frames), read first 100 and sample, but for research lab videos count all
    max_count_limit = 10000
    while decoded_count < max_count_limit:
        ret, _ = cap.read()
        if not ret:
            break
        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        pos_sec = pos_msec / 1000.0 if pos_msec >= 0 else decoded_count / (cv_nominal_fps or 30.0)
        timestamps.append(pos_sec)
        decoded_count += 1
    cap.release()

    if decoded_count == 0:
        raise VideoCorruptionError("Video container opened, but 0 frames could be decoded.")

    # Calculate actual observed duration
    if len(timestamps) > 1 and timestamps[-1] > timestamps[0]:
        observed_duration = timestamps[-1] - timestamps[0]
    elif cv_nominal_fps > 0:
        observed_duration = decoded_count / cv_nominal_fps
    else:
        observed_duration = 1.0

    observed_fps = decoded_count / observed_duration if observed_duration > 0 else float(decoded_count)
    nominal_fps = cv_nominal_fps if cv_nominal_fps > 0 else observed_fps
    
    fps_discrepancy = observed_fps / nominal_fps if nominal_fps > 0 else 1.0
    is_vfr = abs(fps_discrepancy - 1.0) > 0.05

    # 2. Probe with ffprobe to enrich audio and codec information
    ffprobe_data = probe_with_ffprobe(str(path))
    v_codec = "unknown"
    a_meta = None
    has_audio = False
    
    if ffprobe_data and "streams" in ffprobe_data:
        for s in ffprobe_data["streams"]:
            c_type = s.get("codec_type")
            if c_type == "video" and v_codec == "unknown":
                v_codec = s.get("codec_name", "unknown")
                if "avg_frame_rate" in s and "/" in s["avg_frame_rate"]:
                    try:
                        num, den = s["avg_frame_rate"].split("/")
                        if float(den) > 0:
                            nominal_fps = float(num) / float(den)
                    except Exception:
                        pass
            elif c_type == "audio" and a_meta is None:
                has_audio = True
                a_meta = AudioStreamMetadata(
                    codec=s.get("codec_name", "unknown"),
                    sample_rate=int(s.get("sample_rate", 44100)),
                    channels=int(s.get("channels", 2)),
                    duration_sec=float(s.get("duration", observed_duration)),
                    bitrate_kbps=float(s.get("bit_rate", 0)) / 1000.0 if s.get("bit_rate") else None
                )

    video_stream_meta = VideoStreamMetadata(
        codec=v_codec,
        width=width,
        height=height,
        nominal_fps=round(nominal_fps, 3),
        total_frames=decoded_count,
        duration_sec=round(observed_duration, 3)
    )

    metadata = VideoMetadata(
        filepath=str(path),
        filename=path.name,
        filesize_bytes=filesize,
        container_format=ext.replace(".", ""),
        duration_sec=round(observed_duration, 3),
        nominal_fps=round(nominal_fps, 3),
        observed_fps=round(observed_fps, 3),
        fps_discrepancy_ratio=round(fps_discrepancy, 3),
        total_frames_decoded=decoded_count,
        width=width,
        height=height,
        video_stream=video_stream_meta,
        audio_stream=a_meta,
        has_audio=has_audio,
        is_variable_frame_rate=is_vfr,
        is_corrupted=False,
        corruption_reason=None
    )
    
    return metadata
