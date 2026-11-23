"""
Train and Calibrate the Task-Conditioned Reliability Predictor (Experiments 2 & 3).
Executes source-video-level cross-validation and benchmarks:
1. Generic Quality Score Baseline
2. Model-Reported Confidence Baseline
3. Signal-Only Baseline
4. Proposed Task-Conditioned Model
"""
import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.core.logging_config import logger
from app.signal_processing.signal_extractor import analyze_video_signal
from app.task_classifier.evidence_requirements import get_evidence_requirements
from app.task_classifier.models import TaskCategory
from app.reliability.predictor import ReliabilityPredictor
from app.reliability.feature_builder import build_feature_vector
from app.reliability.metrics import evaluate_reliability_predictions

def train_and_evaluate_reliability():
    baseline_json = ROOT / "experiments" / "results" / "baseline_evaluation_results.json"
    if not baseline_json.exists():
        logger.info("Baseline results missing. Running baseline evaluation first...")
        from experiments.run_baselines import evaluate_baselines
        evaluate_baselines()

    with open(baseline_json, "r") as f:
        records = json.load(f)

    logger.info(f"Loaded {len(records)} inference records. Extracting state representations...")

    # Build X and y
    X_full = []
    X_signal_only = []
    y_all = []
    groups = []
    generic_scores = []
    model_confidences = []

    for r in records:
        cat = TaskCategory(r["task_category"])
        reqs = get_evidence_requirements(cat)
        v_path = (settings.DATASETS_DIR / "processed" / r["video_id"])
        if not v_path.exists():
            v_path = (settings.DATASETS_DIR / "raw" / r["video_id"])

        sig = analyze_video_signal(str(v_path), max_frames=20)
        
        # 1. Full task-conditioned vector (49 dimensions)
        x_vec = build_feature_vector(sig, reqs, model_name="mock-videollm-v1", max_frames=16)
        X_full.append(x_vec)

        # 2. Signal-only vector (first 26 dimensions: temporal, spatial, motion, audio)
        X_signal_only.append(x_vec[:26])

        y_all.append(r["is_correct"])
        groups.append(r["source_video_id"])
        generic_scores.append(r["generic_quality_score"])
        model_confidences.append(r["model_confidence"])

    X_full = np.array(X_full, dtype=np.float32)
    X_signal_only = np.array(X_signal_only, dtype=np.float32)
    y_all = np.array(y_all, dtype=np.int32)
    generic_scores = np.array(generic_scores, dtype=np.float64)
    model_confidences = np.array(model_confidences, dtype=np.float64)

    logger.info(f"Dataset matrix shape: {X_full.shape}, Outcome distribution: {np.bincount(y_all).tolist()}")

    # 1. Evaluate Baseline 1: Generic Video Quality Score
    m_generic = evaluate_reliability_predictions(y_all, generic_scores, video_group_ids=groups)

    # 2. Evaluate Baseline 2: Model-Reported Softmax Confidence
    m_conf = evaluate_reliability_predictions(y_all, model_confidences, video_group_ids=groups)

    # 3. Evaluate Signal-Only GBDT Predictor (Unconditioned on task)
    pred_signal = ReliabilityPredictor(model_type="gradient_boosting", calibration_method="platt")
    m_signal = pred_signal.fit(X_signal_only, y_all, source_groups=groups)

    # 4. Evaluate Proposed Task-Conditioned Calibrated Predictor
    pred_task_conditioned = ReliabilityPredictor(model_type="gradient_boosting", calibration_method="platt")
    m_task = pred_task_conditioned.fit(X_full, y_all, source_groups=groups)

    # Also evaluate with Isotonic calibration
    pred_isotonic = ReliabilityPredictor(model_type="gradient_boosting", calibration_method="isotonic")
    m_isotonic = pred_isotonic.fit(X_full, y_all, source_groups=groups)

    # Compare results
    comparison = {
        "baseline_1_generic_vqa": {
            "name": "Generic Video Quality Metric",
            "auroc": m_generic.auroc,
            "auprc": m_generic.auprc,
            "brier_score": m_generic.brier_score,
            "ece": m_generic.expected_calibration_error
        },
        "baseline_2_model_confidence": {
            "name": "Model-Reported Softmax Confidence",
            "auroc": m_conf.auroc,
            "auprc": m_conf.auprc,
            "brier_score": m_conf.brier_score,
            "ece": m_conf.expected_calibration_error
        },
        "baseline_3_signal_only": {
            "name": "Signal Intelligence Only (Unconditioned)",
            "auroc": m_signal.auroc,
            "auprc": m_signal.auprc,
            "brier_score": m_signal.brier_score,
            "ece": m_signal.expected_calibration_error
        },
        "proposed_task_conditioned_platt": {
            "name": "Ours: Task-Conditioned Signal Predictor (Platt Scaling)",
            "auroc": m_task.auroc,
            "auprc": m_task.auprc,
            "brier_score": m_task.brier_score,
            "ece": m_task.expected_calibration_error
        },
        "proposed_task_conditioned_isotonic": {
            "name": "Ours: Task-Conditioned Signal Predictor (Isotonic Regression)",
            "auroc": m_isotonic.auroc,
            "auprc": m_isotonic.auprc,
            "brier_score": m_isotonic.brier_score,
            "ece": m_isotonic.expected_calibration_error
        }
    }

    # Save model artifact
    models_dir = ROOT / "app" / "reliability" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "calibrated_reliability_model.pkl"
    pred_task_conditioned.save(str(model_save_path))

    # Save metrics JSON
    out_json = ROOT / "experiments" / "results" / "reliability_model_metrics.json"
    with open(out_json, "w") as f:
        json.dump(comparison, f, indent=2)

    logger.info("=== Comparative Evaluation Results ===")
    for k, v in comparison.items():
        logger.info(f"[{v['name']}] AUROC={v['auroc']:.4f}, Brier={v['brier_score']:.4f}, ECE={v['ece']:.4f}")

    return comparison

if __name__ == "__main__":
    train_and_evaluate_reliability()
