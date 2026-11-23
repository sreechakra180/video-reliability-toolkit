"""
Comprehensive evaluation metrics for uncertainty calibration, discrimination, and selective prediction.
Computes AUROC, AUPRC, Brier Score, Expected Calibration Error (ECE), and Risk-Coverage curves.
"""
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss

from app.reliability.models import ReliabilityMetrics, CalibrationBin, RiskCoveragePoint

def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> Tuple[float, List[CalibrationBin]]:
    """
    Compute Expected Calibration Error (ECE) and reliability diagram bins.
    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_assignments = np.digitize(y_prob, bins) - 1
    bin_assignments = np.clip(bin_assignments, 0, n_bins - 1)

    n_samples = len(y_true)
    ece = 0.0
    bin_models = []

    for i in range(n_bins):
        mask = bin_assignments == i
        count = int(np.sum(mask))
        b_min = float(bins[i])
        b_max = float(bins[i + 1])

        if count > 0:
            mean_conf = float(np.mean(y_prob[mask]))
            emp_acc = float(np.mean(y_true[mask]))
            abs_err = abs(emp_acc - mean_conf)
            ece += (count / n_samples) * abs_err
        else:
            mean_conf = (b_min + b_max) / 2.0
            emp_acc = 0.0

        bin_models.append(CalibrationBin(
            bin_index=i,
            confidence_min=round(b_min, 2),
            confidence_max=round(b_max, 2),
            mean_confidence=round(mean_conf, 4),
            empirical_accuracy=round(emp_acc, 4),
            sample_count=count
        ))

    return float(ece), bin_models

def compute_risk_coverage_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_points: int = 20
) -> List[RiskCoveragePoint]:
    """
    Compute risk-coverage frontier for selective prediction.
    As coverage c decreases (filtering out low confidence samples),
    selective risk (error rate on accepted subset) should monotonically decrease.
    """
    n_samples = len(y_true)
    if n_samples == 0:
        return []

    thresholds = np.linspace(0.0, 1.0, n_points)
    curve_points = []

    for th in thresholds:
        accepted_mask = y_prob >= th
        n_accepted = int(np.sum(accepted_mask))

        if n_accepted == 0:
            coverage = 0.0
            selective_risk = 0.0
        else:
            coverage = float(n_accepted / n_samples)
            # Risk is error rate: 1 - accuracy
            acc = float(np.mean(y_true[accepted_mask]))
            selective_risk = 1.0 - acc

        curve_points.append(RiskCoveragePoint(
            coverage=round(coverage, 4),
            selective_risk=round(selective_risk, 4),
            confidence_threshold=round(float(th), 3)
        ))

    return curve_points

def evaluate_reliability_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    video_group_ids: Optional[List[str]] = None
) -> ReliabilityMetrics:
    """
    Comprehensive evaluation of probabilistic predictions against binary ground-truth outcomes.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)

    # 1. AUROC (handles edge case where only one class is present)
    if len(np.unique(y_true)) > 1:
        auroc = float(roc_auc_score(y_true, y_prob))
        # 2. AUPRC
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        auprc = float(auc(recall, precision))
    else:
        auroc = 0.50
        auprc = float(np.mean(y_true))

    # 3. Brier Score
    brier = float(brier_score_loss(y_true, y_prob))

    # 4. Expected Calibration Error & Bins
    ece, cal_bins = compute_calibration_bins(y_true, y_prob, n_bins=10)

    n_groups = len(set(video_group_ids)) if video_group_ids else len(y_true)

    return ReliabilityMetrics(
        auroc=round(auroc, 4),
        auprc=round(auprc, 4),
        brier_score=round(brier, 4),
        expected_calibration_error=round(ece, 4),
        calibration_bins=cal_bins,
        total_evaluated_samples=len(y_true),
        source_video_clusters=n_groups
    )
