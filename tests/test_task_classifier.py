"""
Unit tests for Query-to-Task Classifier (Module C).
"""
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.task_classifier.classifier import classify_query
from app.task_classifier.models import TaskCategory

def test_ocr_query_classification():
    res = classify_query("Can you read the text on the license plate?")
    assert res.category == TaskCategory.OCR_TEXT_EXTRACTION
    assert res.evidence_requirements.min_laplacian_variance >= 80.0

def test_counting_query_classification():
    res = classify_query("How many times did the ball bounce against the wall?")
    assert res.category == TaskCategory.EVENT_COUNTING
    assert res.evidence_requirements.max_duplication_ratio <= 0.20

def test_action_ordering_query_classification():
    res = classify_query("Did the car turn left before the pedestrian crossed?")
    assert res.category == TaskCategory.ACTION_ORDERING
    assert res.evidence_requirements.min_observed_fps >= 10.0

def test_manual_override():
    res = classify_query("Some vague generic text", manual_category=TaskCategory.AUDIOVISUAL_REASONING)
    assert res.category == TaskCategory.AUDIOVISUAL_REASONING
    assert res.is_manual_override is True
    assert res.evidence_requirements.requires_audio is True
