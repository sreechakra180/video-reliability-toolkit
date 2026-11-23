"""
Data models for structured audit reports.
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from app.signal_processing.models import SignalIntelligenceReport
from app.task_classifier.models import TaskClassificationResult
from app.reliability.models import ReliabilityPrediction
from app.recovery.models import RecoveryDecision
from app.providers.models import InferenceResponse

class TimestampCitation(BaseModel):
    timestamp_sec: float
    frame_index: int
    visual_evidence_description: str
    is_original_evidence: bool = True

class ComprehensiveAuditReport(BaseModel):
    report_id: str
    video_id: str
    video_filepath: str
    prompt: str
    task_classification: TaskClassificationResult
    signal_diagnostics: SignalIntelligenceReport
    reliability_assessment: ReliabilityPrediction
    recovery_decision: RecoveryDecision
    model_inference: Optional[InferenceResponse] = None
    supporting_timestamps: List[TimestampCitation] = Field(default_factory=list)
    unresolved_uncertainties: List[str] = Field(default_factory=list)
    overall_status: str = Field(description="'VERIFIED', 'RECOVERED', 'ABSTAINED', or 'HIGH_RISK'")
    generated_at: str
