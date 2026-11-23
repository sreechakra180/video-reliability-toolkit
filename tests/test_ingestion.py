"""
Unit tests for Video Ingestion (Module A).
Tests metadata extraction, duration, nominal vs observed FPS, and corruption detection.
"""
import os
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ingestion.video_metadata import extract_video_metadata, VideoCorruptionError
from app.ingestion.frame_extractor import extract_frames
from datasets.synthetic.generate_synthetic_suite import build_test_suite

@pytest.fixture(scope="module")
def synthetic_suite():
    return build_test_suite()

def test_clean_video_metadata(synthetic_suite):
    clean_path = synthetic_suite["clean"]
    meta = extract_video_metadata(clean_path)
    
    assert meta.filename == "clean_30fps.mp4"
    assert meta.filesize_bytes > 0
    assert meta.duration_sec >= 1.5
    assert meta.width == 640
    assert meta.height == 480
    assert abs(meta.nominal_fps - 30.0) < 1.0
    assert abs(meta.observed_fps - 30.0) < 2.0
    assert meta.is_corrupted is False

def test_low_fps_video_metadata(synthetic_suite):
    low_path = synthetic_suite["low_fps"]
    meta = extract_video_metadata(low_path)
    
    assert meta.observed_fps <= 5.0
    assert meta.duration_sec >= 1.0
    assert meta.total_frames_decoded == 4

def test_frame_extraction(synthetic_suite):
    clean_path = synthetic_suite["clean"]
    frames, timestamps, result = extract_frames(clean_path, max_frames=10)
    
    assert len(frames) == 10
    assert len(timestamps) == 10
    assert frames[0].shape == (480, 640, 3)
    assert timestamps[-1] > timestamps[0]
    assert result.total_extracted == 10

def test_corrupted_file_handling(tmp_path):
    fake_video = tmp_path / "corrupted.mp4"
    fake_video.write_bytes(b"NOT A REAL VIDEO HEADER GARBAGE DATA")
    
    with pytest.raises(VideoCorruptionError):
        extract_video_metadata(str(fake_video))

def test_nonexistent_file_handling():
    with pytest.raises(FileNotFoundError):
        extract_video_metadata("non_existent_file_12345.mp4")
