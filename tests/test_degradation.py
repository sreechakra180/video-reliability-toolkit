"""
Unit tests for Controlled Degradation Laboratory (Module E).
Validates transformations, reproducibility, random seed adherence, and metadata generation.
"""
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.degradation.laboratory import DegradationLaboratory
from app.degradation.models import DegradationType, DegradationConfig
from datasets.synthetic.generate_synthetic_suite import build_test_suite
from app.ingestion.video_metadata import extract_video_metadata

@pytest.fixture(scope="module")
def synthetic_suite():
    return build_test_suite()

def test_fps_reduction_transformation(synthetic_suite, tmp_path):
    lab = DegradationLaboratory(output_dir=str(tmp_path))
    clean_p = synthetic_suite["clean"]
    
    cfg = DegradationConfig(
        transformation_type=DegradationType.FPS_REDUCTION,
        severity=0.8,
        parameters={"target_fps": 5.0},
        seed=101
    )
    res = lab.apply_degradation(clean_p, cfg)
    
    assert Path(res.degraded_filepath).exists()
    assert res.output_fps <= 6.0
    meta = extract_video_metadata(res.degraded_filepath)
    assert meta.observed_fps <= 6.0

def test_frame_duplication_transformation(synthetic_suite, tmp_path):
    lab = DegradationLaboratory(output_dir=str(tmp_path))
    clean_p = synthetic_suite["clean"]
    
    cfg = DegradationConfig(
        transformation_type=DegradationType.FRAME_DUPLICATION,
        severity=0.7,
        parameters={"dup_ratio": 0.6},
        seed=202
    )
    res = lab.apply_degradation(clean_p, cfg)
    
    assert Path(res.degraded_filepath).exists()
    assert res.transformation_type == "frame_duplication"

def test_gaussian_blur_transformation(synthetic_suite, tmp_path):
    lab = DegradationLaboratory(output_dir=str(tmp_path))
    clean_p = synthetic_suite["clean"]
    
    cfg = DegradationConfig(
        transformation_type=DegradationType.GAUSSIAN_BLUR,
        severity=0.9,
        parameters={"ksize": 15, "sigma": 5.0},
        seed=303
    )
    res = lab.apply_degradation(clean_p, cfg)
    
    assert Path(res.degraded_filepath).exists()
    assert res.is_evidence_observable is True or res.unobservable_reason is not None

def test_deterministic_seed_reproducibility(synthetic_suite, tmp_path):
    lab = DegradationLaboratory(output_dir=str(tmp_path))
    clean_p = synthetic_suite["clean"]
    
    cfg1 = DegradationConfig(transformation_type=DegradationType.GAUSSIAN_NOISE, severity=0.5, seed=42)
    cfg2 = DegradationConfig(transformation_type=DegradationType.GAUSSIAN_NOISE, severity=0.5, seed=42)
    
    res1 = lab.apply_degradation(clean_p, cfg1, output_filename="noise_run1.mp4")
    res2 = lab.apply_degradation(clean_p, cfg2, output_filename="noise_run2.mp4")
    
    bytes1 = Path(res1.degraded_filepath).read_bytes()
    bytes2 = Path(res2.degraded_filepath).read_bytes()
    assert bytes1 == bytes2  # exact binary deterministic reproducibility
