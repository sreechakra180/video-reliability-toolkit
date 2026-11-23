"""
Unit tests for Task-Conditioned Reliability Predictor and Calibration Metrics (Module D).
"""
import sys
import pytest
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.reliability.predictor import ReliabilityPredictor
from app.reliability.metrics import (
    evaluate_reliability_predictions,
    compute_calibration_bins,
    compute_risk_coverage_curve
)
from app.reliability.feature_builder import build_feature_vector
from app.signal_processing.signal_extractor import analyze_video_signal
from app.task_classifier.evidence_requirements import get_evidence_requirements
from app.task_classifier.models import TaskCategory
from datasets.synthetic.generate_synthetic_suite import build_test_suite

@pytest.fixture(scope="module")
def synthetic_suite():
    return build_test_suite()

def test_metrics_calculation():
    # Synthetic ground truth and predictions
    y_true = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 0])
    y_prob = np.array([0.9, 0.85, 0.8, 0.2, 0.1, 0.75, 0.3, 0.65, 0.4, 0.15])
    
    metrics = evaluate_reliability_predictions(y_true, y_prob)
    assert metrics.auroc >= 0.80
    assert metrics.brier_score < 0.25
    assert 0.0 <= metrics.expected_calibration_error <= 1.0
    assert len(metrics.calibration_bins) == 10

def test_risk_coverage_curve():
    y_true = np.array([1, 1, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.2])
    
    curve = compute_risk_coverage_curve(y_true, y_prob, n_points=5)
    assert len(curve) == 5
    # When threshold is 0.0, coverage is 1.0 (100% accepted)
    assert curve[0].coverage == 1.0
    # Higher threshold filters errors, selective risk should decrease
    assert curve[-1].selective_risk <= curve[0].selective_risk

def test_reliability_predictor_fit_and_predict(synthetic_suite):
    clean_p = synthetic_suite["clean"]
    blur_p = synthetic_suite["blur"]
    
    sig_clean = analyze_video_signal(clean_p, max_frames=20)
    sig_blur = analyze_video_signal(blur_p, max_frames=20)
    
    reqs_ocr = get_evidence_requirements(TaskCategory.OCR_TEXT_EXTRACTION)
    
    # Clean fallback when uncalibrated
    predictor = ReliabilityPredictor(model_type="logistic", calibration_method="platt")
    pred_uncalib = predictor.predict(sig_clean, reqs_ocr)
    assert pred_uncalib.is_calibrated is False
    assert 0.0 <= pred_uncalib.calibrated_probability <= 1.0

    # Fit with synthetic dataset: 4 source videos (2 clean, 2 blurred)
    x1 = build_feature_vector(sig_clean, reqs_ocr)
    x2 = build_feature_vector(sig_blur, reqs_ocr)
    
    # 20 samples across 4 distinct source videos
    X = np.vstack([x1, x1, x2, x2] * 5)
    y = np.array([1, 1, 0, 0] * 5)
    groups = ["vid1", "vid2", "vid3", "vid4"] * 5
    
    metrics = predictor.fit(X, y, source_groups=groups)
    assert predictor.is_fitted is True
    assert metrics.auroc >= 0.80

    pred_clean = predictor.predict(sig_clean, reqs_ocr)
    pred_blur = predictor.predict(sig_blur, reqs_ocr)
    
    # High confidence on clean, low on blur
    assert pred_clean.calibrated_probability > pred_blur.calibrated_probability
    assert pred_clean.risk_tier in ["Low", "Moderate"]
    assert pred_blur.risk_tier in ["High", "Critical"]
