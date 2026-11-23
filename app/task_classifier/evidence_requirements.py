"""
Evidence requirements dictionary for each video understanding task.
Formalizes the principle that different tasks have radically different signal tolerances.
"""
from app.task_classifier.models import TaskCategory, TaskEvidenceRequirements

TASK_REQUIREMENTS = {
    TaskCategory.SCENE_UNDERSTANDING: TaskEvidenceRequirements(
        category=TaskCategory.SCENE_UNDERSTANDING,
        description="Holistic scene description, context, and environment setting identification.",
        min_resolution_height=240,
        min_laplacian_variance=20.0,
        min_observed_fps=1.0,
        max_duplication_ratio=0.80,
        max_interval_gap_sec=2.0,
        requires_audio=False
    ),
    TaskCategory.OBJECT_IDENTIFICATION: TaskEvidenceRequirements(
        category=TaskCategory.OBJECT_IDENTIFICATION,
        description="Detecting and naming prominent foreground objects and entities.",
        min_resolution_height=360,
        min_laplacian_variance=40.0,
        min_observed_fps=2.0,
        max_duplication_ratio=0.70,
        max_interval_gap_sec=1.5,
        requires_audio=False
    ),
    TaskCategory.SMALL_OBJECT_RECOGNITION: TaskEvidenceRequirements(
        category=TaskCategory.SMALL_OBJECT_RECOGNITION,
        description="Identifying small, subtle, or distant objects requiring high spatial pixel density.",
        min_resolution_height=720,
        min_laplacian_variance=120.0,
        min_observed_fps=4.0,
        max_duplication_ratio=0.50,
        max_interval_gap_sec=1.0,
        requires_audio=False
    ),
    TaskCategory.OCR_TEXT_EXTRACTION: TaskEvidenceRequirements(
        category=TaskCategory.OCR_TEXT_EXTRACTION,
        description="Reading textual inscriptions, license plates, signs, timestamps, or documents.",
        min_resolution_height=480,
        min_laplacian_variance=100.0,
        min_observed_fps=2.0,
        max_duplication_ratio=0.80,
        max_interval_gap_sec=1.5,
        requires_audio=False
    ),
    TaskCategory.TEMPORAL_EVENT_DETECTION: TaskEvidenceRequirements(
        category=TaskCategory.TEMPORAL_EVENT_DETECTION,
        description="Locating exact timestamps or time intervals when a specific event occurs.",
        min_resolution_height=360,
        min_laplacian_variance=30.0,
        min_observed_fps=12.0,
        max_duplication_ratio=0.30,
        max_interval_gap_sec=0.25,
        requires_audio=False
    ),
    TaskCategory.EVENT_COUNTING: TaskEvidenceRequirements(
        category=TaskCategory.EVENT_COUNTING,
        description="Counting discrete repetitions of actions or rapid cyclical events (e.g. bounces, repetitions).",
        min_resolution_height=360,
        min_laplacian_variance=35.0,
        min_observed_fps=15.0,
        max_duplication_ratio=0.15,
        max_interval_gap_sec=0.20,
        requires_audio=False
    ),
    TaskCategory.ACTION_ORDERING: TaskEvidenceRequirements(
        category=TaskCategory.ACTION_ORDERING,
        description="Verifying chronological order of sequential sub-events (e.g. did A happen before B?).",
        min_resolution_height=360,
        min_laplacian_variance=30.0,
        min_observed_fps=10.0,
        max_duplication_ratio=0.25,
        max_interval_gap_sec=0.35,
        requires_audio=False
    ),
    TaskCategory.ACTION_VERIFICATION: TaskEvidenceRequirements(
        category=TaskCategory.ACTION_VERIFICATION,
        description="Binary verification of whether an action completed successfully or was interrupted.",
        min_resolution_height=360,
        min_laplacian_variance=35.0,
        min_observed_fps=12.0,
        max_duplication_ratio=0.30,
        max_interval_gap_sec=0.30,
        requires_audio=False
    ),
    TaskCategory.MOTION_UNDERSTANDING: TaskEvidenceRequirements(
        category=TaskCategory.MOTION_UNDERSTANDING,
        description="Analyzing speed, trajectory, direction of movement, and optical flow changes.",
        min_resolution_height=360,
        min_laplacian_variance=30.0,
        min_observed_fps=15.0,
        max_duplication_ratio=0.20,
        max_interval_gap_sec=0.25,
        requires_audio=False
    ),
    TaskCategory.AUDIOVISUAL_REASONING: TaskEvidenceRequirements(
        category=TaskCategory.AUDIOVISUAL_REASONING,
        description="Reasoning over synchronized sound events and visual cues (e.g. speaker attribution, sound causality).",
        min_resolution_height=360,
        min_laplacian_variance=30.0,
        min_observed_fps=10.0,
        max_duplication_ratio=0.40,
        max_interval_gap_sec=0.30,
        requires_audio=True
    ),
}

def get_evidence_requirements(category: TaskCategory) -> TaskEvidenceRequirements:
    return TASK_REQUIREMENTS.get(category, TASK_REQUIREMENTS[TaskCategory.SCENE_UNDERSTANDING])
