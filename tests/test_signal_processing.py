"""
Unit tests for Video Signal Intelligence (Module B).
Tests extraction and assertions for temporal, spatial, motion, and diagnostic risk scoring.
"""
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.signal_processing.signal_extractor import analyze_video_signal
from datasets.synthetic.generate_synthetic_suite import build_test_suite

@pytest.fixture(scope="module")
def synthetic_suite():
    return build_test_suite()

def test_clean_video_signal(synthetic_suite):
    clean_path = synthetic_suite["clean"]
    report = analyze_video_signal(clean_path, max_frames=60)
    
    assert report.temporal.observed_fps >= 25.0
    assert report.temporal.duplication_ratio < 0.10
    assert report.spatial.laplacian_variance > 100.0  # clean text & circles have high variance
    assert report.spatial.width == 640
    assert report.spatial.height == 480
    assert report.diagnostic_risk_score < 0.25
    assert report.risk_tier in ["Low", "Moderate"]

def test_blur_video_signal_detection(synthetic_suite):
    clean_path = synthetic_suite["clean"]
    blur_path = synthetic_suite["blur"]
    
    clean_report = analyze_video_signal(clean_path, max_frames=30)
    blur_report = analyze_video_signal(blur_path, max_frames=30)
    
    # Assert blur video has significantly lower Laplacian variance and lower sharpness
    assert blur_report.spatial.laplacian_variance < clean_report.spatial.laplacian_variance * 0.5
    assert blur_report.spatial.sharpness_gradient_mean < clean_report.spatial.sharpness_gradient_mean
    assert any("blur" in flaw.lower() for flaw in blur_report.detected_flaws)

def test_duplication_video_signal_detection(synthetic_suite):
    clean_path = synthetic_suite["clean"]
    dup_path = synthetic_suite["duplicate"]
    
    clean_report = analyze_video_signal(clean_path, max_frames=60)
    dup_report = analyze_video_signal(dup_path, max_frames=60)
    
    # Assert duplicate video has noticeably higher duplication ratio
    assert dup_report.temporal.duplication_ratio > clean_report.temporal.duplication_ratio
    assert dup_report.temporal.duplication_ratio > 0.30
    assert any("duplication" in flaw.lower() for flaw in dup_report.detected_flaws)

def test_low_fps_signal_detection(synthetic_suite):
    low_path = synthetic_suite["low_fps"]
    report = analyze_video_signal(low_path)
    
    assert report.temporal.observed_fps <= 5.0
    assert any("low observed frame rate" in flaw.lower() for flaw in report.detected_flaws)
    assert report.diagnostic_risk_score > 0.30
