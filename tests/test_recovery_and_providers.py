"""
Unit tests for Provider Adapters (Module F) and Recovery Policy Engine (Module G).
"""
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.providers.mock_provider import MockVideoLLMProvider
from app.providers.models import InferenceRequest
from app.recovery.policy import RecoveryPolicyEngine, RecoveryActionType
from app.signal_processing.signal_extractor import analyze_video_signal
from app.task_classifier.evidence_requirements import get_evidence_requirements
from app.task_classifier.models import TaskCategory
from datasets.synthetic.generate_synthetic_suite import build_test_suite

@pytest.fixture(scope="module")
def synthetic_suite():
    return build_test_suite()

def test_mock_provider_offline_inference(synthetic_suite):
    clean_p = synthetic_suite["clean"]
    provider = MockVideoLLMProvider()
    
    assert provider.is_available() is True
    
    req = InferenceRequest(
        video_path=clean_p,
        prompt="Please read the text string on the sign",
        max_frames=16
    )
    resp = provider.generate(req)
    
    assert resp.provider_name == "mock"
    assert resp.is_mock is True
    assert resp.latency_ms > 0
    assert "TEST-PLATE-409" in resp.response_text
    assert resp.raw_confidence > 0.80

def test_mock_provider_degradation_failure(synthetic_suite):
    blur_p = synthetic_suite["blur"]
    provider = MockVideoLLMProvider()
    
    req = InferenceRequest(
        video_path=blur_p,
        prompt="Please read the text string on the sign",
        max_frames=16
    )
    resp = provider.generate(req)
    
    # Provider accurately simulates failure when blur degrades evidence
    assert resp.raw_confidence < 0.30
    assert "blur" in resp.response_text.lower() or "cannot" in resp.response_text.lower()

def test_recovery_policy_direct_inference(synthetic_suite):
    clean_p = synthetic_suite["clean"]
    sig = analyze_video_signal(clean_p, max_frames=20)
    reqs = get_evidence_requirements(TaskCategory.SCENE_UNDERSTANDING)
    
    engine = RecoveryPolicyEngine()
    decision = engine.decide_action(sig, reqs, predicted_reliability=0.90)
    
    assert decision.selected_action == RecoveryActionType.DIRECT_INFERENCE
    assert decision.is_restored_evidence is False

def test_recovery_policy_abstention(synthetic_suite):
    low_p = synthetic_suite["low_fps"]
    sig = analyze_video_signal(low_p)
    reqs = get_evidence_requirements(TaskCategory.EVENT_COUNTING)  # requires >= 15 FPS
    
    engine = RecoveryPolicyEngine()
    # If video is only 2 FPS, event counting cannot be recovered: must abstain!
    decision = engine.decide_action(sig, reqs, predicted_reliability=0.20)
    
    assert decision.selected_action == RecoveryActionType.ABSTENTION
    assert decision.abstention_report is not None
    assert "failed pre-flight gate" in decision.abstention_report
