"""
Report Generator for structured machine-readable JSON and human-readable Markdown audit trails.
"""
import uuid
from datetime import datetime, timezone
from typing import Optional, List
from pathlib import Path
import json

from app.signal_processing.models import SignalIntelligenceReport
from app.task_classifier.models import TaskClassificationResult
from app.reliability.models import ReliabilityPrediction
from app.recovery.models import RecoveryDecision, RecoveryActionType
from app.providers.models import InferenceResponse
from app.reporting.models import ComprehensiveAuditReport, TimestampCitation

def generate_audit_report(
    video_filepath: str,
    prompt: str,
    task_classification: TaskClassificationResult,
    signal_diagnostics: SignalIntelligenceReport,
    reliability_assessment: ReliabilityPrediction,
    recovery_decision: RecoveryDecision,
    model_inference: Optional[InferenceResponse] = None,
    supporting_timestamps: Optional[List[TimestampCitation]] = None
) -> ComprehensiveAuditReport:
    """
    Construct a unified, verifiable audit report adhering to Module H requirements.
    """
    rep_id = f"REP-{uuid.uuid4().hex[:8].upper()}"
    ts_now = datetime.now(timezone.utc).isoformat()

    uncertainties = []
    if reliability_assessment.calibrated_probability < 0.60:
        uncertainties.append(f"Calibrated probability of correct inference is low ({reliability_assessment.calibrated_probability:.2f}).")
    for flaw in signal_diagnostics.detected_flaws:
        if "pristine" not in flaw.lower():
            uncertainties.append(f"Physical Signal Risk: {flaw}")

    if recovery_decision.selected_action == RecoveryActionType.ABSTENTION:
        status = "ABSTAINED"
    elif recovery_decision.selected_action == RecoveryActionType.DIRECT_INFERENCE:
        status = "VERIFIED" if reliability_assessment.calibrated_probability >= 0.80 else "HIGH_RISK"
    else:
        status = "RECOVERED"

    report = ComprehensiveAuditReport(
        report_id=rep_id,
        video_id=Path(video_filepath).name,
        video_filepath=video_filepath,
        prompt=prompt,
        task_classification=task_classification,
        signal_diagnostics=signal_diagnostics,
        reliability_assessment=reliability_assessment,
        recovery_decision=recovery_decision,
        model_inference=model_inference,
        supporting_timestamps=supporting_timestamps or [],
        unresolved_uncertainties=uncertainties,
        overall_status=status,
        generated_at=ts_now
    )
    return report

def format_markdown_report(report: ComprehensiveAuditReport) -> str:
    """
    Render a technical markdown audit document from a ComprehensiveAuditReport.
    """
    sig = report.signal_diagnostics
    rel = report.reliability_assessment
    rec = report.recovery_decision
    task = report.task_classification
    inf = report.model_inference

    md = f"""# Video Intelligence Reliability Audit Report
**Report ID**: `{report.report_id}`  
**Generated At**: {report.generated_at}  
**Overall Status**: **{report.overall_status}**

---

## 1. Video & Task Specification
- **Video File**: `{report.video_id}`
- **User Prompt**: *"{report.prompt}"*
- **Classified Task**: `{task.category.value}` (Confidence: {task.confidence*100:.1f}%)
- **Task Evidence Requirements**:
  - Min Resolution: {task.evidence_requirements.min_resolution_height}p
  - Min Sharpness (Laplacian Var): {task.evidence_requirements.min_laplacian_variance:.1f}
  - Min Observed FPS: {task.evidence_requirements.min_observed_fps:.1f}
  - Max Frame Duplication: {task.evidence_requirements.max_duplication_ratio*100:.1f}%

---

## 2. Video Physical Signal Diagnostics
| Feature Domain | Metric | Measured Value | Standard Tolerance |
|---|---|---|---|
| **Temporal** | Observed FPS | `{sig.temporal.observed_fps:.2f}` | >= {task.evidence_requirements.min_observed_fps} FPS |
| **Temporal** | Frame Duplication Ratio | `{sig.temporal.duplication_ratio*100:.1f}%` | <= {task.evidence_requirements.max_duplication_ratio*100:.1f}% |
| **Temporal** | Interval Variance (\\sigma^2_{{\\Delta t}}) | `{sig.temporal.interval_variance_sec2:.6f} s^2` | Regular interval |
| **Spatial** | Blur (Laplacian Variance) | `{sig.spatial.laplacian_variance:.2f}` | >= {task.evidence_requirements.min_laplacian_variance:.1f} |
| **Spatial** | Michelson Contrast | `{sig.spatial.contrast_michelson:.3f}` | Dynamic range |
| **Spatial** | Spatial Noise Variance | `{sig.spatial.noise_variance:.2f}` | Low noise |
| **Motion** | Flow Magnitude (Farneback) | `{sig.motion.flow_magnitude_mean:.2f} px/f` | Dynamic motion |
| **Audio** | Audio Track Present | `{sig.audio.has_audio}` | Required: {task.evidence_requirements.requires_audio} |

**Detected Physical Flaws**:
"""
    for flaw in sig.detected_flaws:
        md += f"- {flaw}\n"

    md += f"""
---

## 3. Reliability Assessment & Calibration Status
- **Heuristic Diagnostic Risk Score**: `{rel.heuristic_diagnostic_score:.3f}` (Rule-based pre-flight score)
- **Uncalibrated Model Prediction**: `{rel.uncalibrated_prediction_proba:.3f}`
- **Calibrated Probability of Success**: **`{rel.calibrated_probability:.3f}`**
- **Calibration Status**: `{"CALIBRATED (" + rel.calibration_method + ")" if rel.is_calibrated else "UNCALIBRATED HEURISTIC"}`
- **Risk Tier**: **{rel.risk_tier}**
- **95% Confidence Interval**: `[{rel.confidence_interval_95[0]:.3f}, {rel.confidence_interval_95[1]:.3f}]`

---

## 4. Recovery & Routing Decision
- **Action Taken**: `{rec.selected_action.value}`
- **Rationale**: {rec.rationale}
- **Original vs Restored Evidence**: `{"Processed / Filtered Content" if rec.is_restored_evidence else "Original Unmodified Source Footage"}`
- **Target Model Selected**: `{rec.suggested_model}`
- **Target Sampling Rate**: `{rec.suggested_sampling_fps:.1f} FPS`

---

## 5. Model Inference & Grounding
"""
    if inf:
        md += f"""- **Model Backbone**: `{inf.provider_name}/{inf.model_name}`
- **Latency**: `{inf.latency_ms:.1f} ms`
- **Tokens**: Prompt={inf.token_usage.prompt_tokens if inf.token_usage else "N/A"}, Completion={inf.token_usage.completion_tokens if inf.token_usage else "N/A"}
- **Model Output**:
> {inf.response_text}
"""
    else:
        md += "_No downstream inference executed (Abstained by Pre-Flight Reliability Gateway)._\n"

    if report.unresolved_uncertainties:
        md += "\n## 6. Unresolved Uncertainties\n"
        for u in report.unresolved_uncertainties:
            md += f"- ⚠️ {u}\n"

    return md
