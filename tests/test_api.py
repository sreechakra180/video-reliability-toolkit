"""
Integration tests for FastAPI REST API endpoints.
"""
import sys
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app
from datasets.synthetic.generate_synthetic_suite import build_test_suite

client = TestClient(app)

@pytest.fixture(scope="module")
def synthetic_suite():
    return build_test_suite()

def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["ffmpeg_available"] is True

def test_analyze_video_endpoint(synthetic_suite):
    clean_p = synthetic_suite["clean"]
    resp = client.post("/api/v1/videos/analyze", data={"video_path": clean_p})
    assert resp.status_code == 200
    data = resp.json()
    assert "temporal" in data
    assert "spatial" in data
    assert "diagnostic_risk_score" in data
    assert data["temporal"]["observed_fps"] > 20.0

def test_degrade_video_endpoint(synthetic_suite, tmp_path):
    clean_p = synthetic_suite["clean"]
    payload = {
        "video_path": clean_p,
        "transformation_type": "gaussian_blur",
        "severity": 0.5,
        "parameters": {},
        "seed": 42
    }
    resp = client.post("/api/v1/videos/degrade", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["transformation_type"] == "gaussian_blur"
    assert Path(data["degraded_filepath"]).exists()

def test_evaluate_inference_endpoint(synthetic_suite):
    clean_p = synthetic_suite["clean"]
    payload = {
        "video_path": clean_p,
        "prompt": "Please read the text string on the banner.",
        "provider_name": "mock",
        "apply_recovery": True
    }
    resp = client.post("/api/v1/evaluate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "report_id" in data
    assert "reliability_assessment" in data
    assert "recovery_decision" in data
    assert data["overall_status"] in ["VERIFIED", "RECOVERED", "HIGH_RISK", "ABSTAINED"]

    # Verify retrieval endpoint
    rep_id = data["report_id"]
    get_resp = client.get(f"/api/v1/reports/{rep_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["report_id"] == rep_id

    # Verify Markdown export
    md_resp = client.get(f"/api/v1/reports/{rep_id}?format=markdown")
    assert md_resp.status_code == 200
    assert "# Video Intelligence Reliability Audit Report" in md_resp.json()["content"]
