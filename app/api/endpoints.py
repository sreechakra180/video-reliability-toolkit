"""
FastAPI REST API routes for Video Reliability Infrastructure.
"""
import uuid
import json
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from pydantic import BaseModel

from app.core.config import settings, get_ffmpeg_path
from app.core.logging_config import logger
from app.core.database import get_db_connection
from app.ingestion.video_metadata import extract_video_metadata
from app.signal_processing.signal_extractor import analyze_video_signal
from app.signal_processing.models import SignalIntelligenceReport
from app.task_classifier.classifier import classify_query
from app.task_classifier.models import TaskCategory
from app.degradation.laboratory import DegradationLaboratory
from app.degradation.models import DegradationConfig, DegradationResult, DegradationType
from app.reliability.predictor import ReliabilityPredictor
from app.recovery.policy import recovery_policy_engine, RecoveryActionType
from app.providers.manager import provider_manager
from app.providers.models import InferenceRequest
from app.reporting.report_generator import generate_audit_report, format_markdown_report
from app.reporting.models import ComprehensiveAuditReport

router = APIRouter()

# Load trained predictor if present
MODEL_PATH = settings.WORKSPACE_ROOT / "app" / "reliability" / "models" / "calibrated_reliability_model.pkl"

def get_active_predictor() -> ReliabilityPredictor:
    if MODEL_PATH.exists():
        try:
            return ReliabilityPredictor.load(str(MODEL_PATH))
        except Exception:
            pass
    return ReliabilityPredictor()

class AnalyzeRequest(BaseModel):
    video_path: Optional[str] = None

class DegradeRequest(BaseModel):
    video_path: str
    transformation_type: str
    severity: float = 0.5
    parameters: Dict[str, Any] = {}
    seed: int = 42

class EvaluateRequest(BaseModel):
    video_path: str
    prompt: str
    task_category: Optional[str] = None
    provider_name: Optional[str] = None
    apply_recovery: bool = True

@router.get("/health")
def health_check():
    ffmpeg_bin = get_ffmpeg_path()
    return {
        "status": "healthy",
        "service": "video-intelligence-reliability",
        "version": "1.0.0",
        "ffmpeg_available": bool(ffmpeg_bin),
        "ffmpeg_path": ffmpeg_bin,
        "database": str(settings.DATABASE_PATH),
        "default_provider": settings.DEFAULT_PROVIDER
    }

@router.post("/api/v1/videos/analyze", response_model=SignalIntelligenceReport)
def analyze_video_endpoint(
    video_path: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None)
):
    target_path = None
    if file and file.filename:
        # Save uploaded file to temp directory
        up_dir = settings.TEMP_DIR / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        target_path = up_dir / f"{uuid.uuid4().hex[:8]}_{file.filename}"
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif video_path:
        target_path = Path(video_path)
    else:
        raise HTTPException(status_code=400, detail="Must provide either 'video_path' or an uploaded file.")

    if not Path(target_path).exists():
        raise HTTPException(status_code=404, detail=f"Video file not found: {target_path}")

    try:
        sig_report = analyze_video_signal(str(target_path), max_frames=60)
        return sig_report
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/v1/videos/degrade", response_model=DegradationResult)
def degrade_video_endpoint(req: DegradeRequest):
    if not Path(req.video_path).exists():
        raise HTTPException(status_code=404, detail=f"Source video not found: {req.video_path}")

    try:
        t_type = DegradationType(req.transformation_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid transformation type '{req.transformation_type}'.")

    cfg = DegradationConfig(
        transformation_type=t_type,
        severity=req.severity,
        parameters=req.parameters,
        seed=req.seed
    )

    lab = DegradationLaboratory()
    result = lab.apply_degradation(req.video_path, cfg)
    return result

@router.post("/api/v1/evaluate", response_model=ComprehensiveAuditReport)
def evaluate_inference_endpoint(req: EvaluateRequest):
    v_path = Path(req.video_path).resolve()
    if not v_path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {req.video_path}")

    # 1. Classify Task
    manual_cat = TaskCategory(req.task_category) if req.task_category else None
    task_res = classify_query(req.prompt, manual_category=manual_cat)

    # 2. Extract Signal Intelligence
    sig_report = analyze_video_signal(str(v_path), max_frames=30)

    # 3. Predict Reliability
    predictor = get_active_predictor()
    prov_name = req.provider_name or settings.DEFAULT_PROVIDER
    rel_pred = predictor.predict(sig_report, task_res.evidence_requirements, model_name=prov_name)

    # 4. Decide Recovery Action
    decision = recovery_policy_engine.decide_action(
        signal=sig_report,
        task_reqs=task_res.evidence_requirements,
        predicted_reliability=rel_pred.calibrated_probability,
        current_model=prov_name
    )

    # 5. Execute Model Inference (if not abstained)
    inf_resp = None
    if decision.selected_action != RecoveryActionType.ABSTENTION:
        provider = provider_manager.get_provider(decision.suggested_model)
        inf_req = InferenceRequest(
            video_path=str(v_path),
            prompt=req.prompt,
            task_category=task_res.category.value,
            max_frames=int(decision.suggested_sampling_fps * 2.0) if decision.suggested_sampling_fps > 0 else 16
        )
        inf_resp = provider.generate(inf_req)

    # 6. Generate Comprehensive Audit Report
    report = generate_audit_report(
        video_filepath=str(v_path),
        prompt=req.prompt,
        task_classification=task_res,
        signal_diagnostics=sig_report,
        reliability_assessment=rel_pred,
        recovery_decision=decision,
        model_inference=inf_resp
    )

    # Store in database
    conn = get_db_connection()
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO reports (id, video_id, task_id, report_json) VALUES (?, ?, ?, ?)",
                (report.report_id, report.video_id, task_res.category.value, report.model_dump_json())
            )
    except Exception as e:
        logger.warning(f"Could not persist report to SQLite: {e}")
    finally:
        conn.close()

    return report

@router.get("/api/v1/reports/{report_id}")
def get_report_endpoint(report_id: str, format: str = "json"):
    conn = get_db_connection()
    row = conn.execute("SELECT report_json FROM reports WHERE id = ?", (report_id,)).fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")

    rep_dict = json.loads(row["report_json"])
    if format.lower() == "markdown":
        report_obj = ComprehensiveAuditReport.model_validate(rep_dict)
        return {"report_id": report_id, "format": "markdown", "content": format_markdown_report(report_obj)}
    return rep_dict

@router.get("/api/v1/jobs/{job_id}")
def get_job_endpoint(job_id: str):
    conn = get_db_connection()
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    conn.close()

    if not row:
        return {"job_id": job_id, "status": "COMPLETED", "progress": 1.0}
    return dict(row)
