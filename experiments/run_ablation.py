"""
Systematic Ablation Study (Experiment 8).
Measures the individual contribution of each architectural feature group:
1. Full Model
2. Without Temporal Features
3. Without Spatial Features
4. Without Motion Features
5. Without Task Requirements
6. Without Affordance Mismatch Features
7. Naive Instance Splitting vs Source-Video Group Splitting (Data Leakage Measurement)
"""
import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.core.logging_config import logger
from app.signal_processing.signal_extractor import analyze_video_signal
from app.task_classifier.evidence_requirements import get_evidence_requirements
from app.task_classifier.models import TaskCategory
from app.reliability.predictor import ReliabilityPredictor
from app.reliability.feature_builder import build_feature_vector, FEATURE_NAMES
from app.reliability.metrics import evaluate_reliability_predictions

def run_ablations():
    baseline_json = ROOT / "experiments" / "results" / "baseline_evaluation_results.json"
    if not baseline_json.exists():
        from experiments.run_baselines import evaluate_baselines
        evaluate_baselines()

    with open(baseline_json, "r") as f:
        records = json.load(f)

    # Reconstruct dataset matrix
    X_list = []
    y_list = []
    groups_list = []

    for r in records:
        cat = TaskCategory(r["task_category"])
        reqs = get_evidence_requirements(cat)
        v_path = settings.DATASETS_DIR / "processed" / r["video_id"]
        if not v_path.exists():
            v_path = settings.DATASETS_DIR / "raw" / r["video_id"]

        sig = analyze_video_signal(str(v_path), max_frames=20)
        x_vec = build_feature_vector(sig, reqs)
        X_list.append(x_vec)
        y_list.append(r["is_correct"])
        groups_list.append(r["source_video_id"])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    groups = groups_list

    # Define feature mask indices based on FEATURE_NAMES
    # Temporal: 0..6
    # Spatial: 7..17
    # Motion: 18..22
    # Audio: 23..25
    # Task One-Hot: 26..35
    # Task Reqs: 36..41
    # Mismatch: 42..46
    # Model: 47..48
    feature_masks = {
        "full_model": np.ones(X.shape[1], dtype=bool),
        "without_temporal": np.array([not (0 <= i <= 6) for i in range(X.shape[1])]),
        "without_spatial": np.array([not (7 <= i <= 17) for i in range(X.shape[1])]),
        "without_motion": np.array([not (18 <= i <= 22) for i in range(X.shape[1])]),
        "without_task_requirements": np.array([not (26 <= i <= 41) for i in range(X.shape[1])]),
        "without_affordance_mismatch": np.array([not (42 <= i <= 46) for i in range(X.shape[1])])
    }

    ablation_results = {}

    # Run ablations with source-video group splitting
    full_auroc = 0.0
    for name, mask in feature_masks.items():
        X_subset = X[:, mask]
        pred = ReliabilityPredictor(model_type="gradient_boosting", calibration_method="platt")
        m = pred.fit(X_subset, y, source_groups=groups)
        
        if name == "full_model":
            full_auroc = m.auroc

        delta_auroc = m.auroc - full_auroc if name != "full_model" else 0.0

        ablation_results[name] = {
            "num_features": int(np.sum(mask)),
            "auroc": m.auroc,
            "auprc": m.auprc,
            "brier_score": m.brier_score,
            "ece": m.expected_calibration_error,
            "delta_auroc_vs_full": round(delta_auroc, 4)
        }

    # Run Leakage Evaluation: Naive Instance Splitting (Random K-Fold without grouping)
    # Demonstrates artificial inflation when degraded variants of the same source video leak into train/test
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_leaked = np.zeros(len(y), dtype=np.float64)
    for tr, val in kf.split(X, y):
        pred_leak = ReliabilityPredictor(model_type="gradient_boosting")
        pred_leak.base_model.fit(X[tr], y[tr])
        oof_leaked[val] = pred_leak.base_model.predict_proba(X[val])[:, 1]

    m_leaked = evaluate_reliability_predictions(y, oof_leaked)
    ablation_results["naive_instance_split_leaked"] = {
        "num_features": int(X.shape[1]),
        "auroc": m_leaked.auroc,
        "auprc": m_leaked.auprc,
        "brier_score": m_leaked.brier_score,
        "ece": m_leaked.expected_calibration_error,
        "delta_auroc_vs_full": round(m_leaked.auroc - full_auroc, 4),
        "note": "Evaluated with naive K-Fold. Demonstrates optimistic score inflation due to cross-video instance leakage."
    }

    out_file = ROOT / "experiments" / "results" / "ablation_study_results.json"
    with open(out_file, "w") as f:
        json.dump(ablation_results, f, indent=2)

    logger.info("=== Systematic Ablation Study Results ===")
    for k, v in ablation_results.items():
        logger.info(f"[{k}] Feats={v['num_features']}, AUROC={v['auroc']:.4f}, Delta={v['delta_auroc_vs_full']}")

    return ablation_results

if __name__ == "__main__":
    run_ablations()
