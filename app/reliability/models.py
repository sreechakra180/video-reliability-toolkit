"""
Data models for reliability prediction, calibration evaluation, and risk-coverage analysis.
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class CalibrationBin(BaseModel):
    bin_index: int
    confidence_min: float
    confidence_max: float
    mean_confidence: float
    empirical_accuracy: float
    sample_count: int

class ReliabilityMetrics(BaseModel):
    auroc: float = Field(description="Area Under the Receiver Operating Characteristic Curve")
    auprc: float = Field(description="Area Under the Precision-Recall Curve")
    brier_score: float = Field(description="Mean squared difference between predicted probabilities and binary outcomes")
    expected_calibration_error: float = Field(description="Weighted average difference between confidence and accuracy")
    calibration_bins: List[CalibrationBin]
    total_evaluated_samples: int
    source_video_clusters: int

class RiskCoveragePoint(BaseModel):
    coverage: float = Field(description="Fraction of samples accepted by confidence threshold")
    selective_risk: float = Field(description="Error rate on the accepted sample fraction")
    confidence_threshold: float

class ReliabilityPrediction(BaseModel):
    heuristic_diagnostic_score: float = Field(
        description="Transparent rule-based baseline risk score [0, 1] (0=low risk, 1=high risk)"
    )
    uncalibrated_prediction_proba: float = Field(
        description="Raw output probability of correct inference before post-hoc calibration"
    )
    calibrated_probability: float = Field(
        description="Properly calibrated probability of successful inference P(correct | video, task, model) in [0, 1]"
    )
    is_calibrated: bool = Field(description="Whether output was calibrated using held-out empirical data")
    calibration_method: str = Field(description="'platt', 'isotonic', or 'uncalibrated'")
    risk_tier: str = Field(description="'Low', 'Moderate', 'High', 'Critical'")
    dominant_risk_factors: List[str]
    confidence_interval_95: List[float] = Field(description="[lower_bound, upper_bound]")
