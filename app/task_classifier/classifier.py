"""
Natural-language query to video understanding task classifier.
Supports automatic pattern matching and manual task selector fallback.
"""
import re
from typing import Optional, Tuple
from app.task_classifier.models import TaskCategory, TaskClassificationResult, TaskEvidenceRequirements
from app.task_classifier.evidence_requirements import get_evidence_requirements

TASK_PATTERNS = {
    TaskCategory.OCR_TEXT_EXTRACTION: [
        r"\b(read|text|ocr|plate|license|sign|words?|letters?|numbers?|written|str|spelling)\b",
        r"\bwhat does the (text|sign|screen|board|shirt) say\b"
    ],
    TaskCategory.EVENT_COUNTING: [
        r"\b(how many times|count|how many (bounces|jumps|steps|events|repetitions|times))\b",
        r"\bnumber of (bounces|actions|repetitions|items)\b"
    ],
    TaskCategory.ACTION_ORDERING: [
        r"\b(order|before|after|chronological|first|second|then|sequence|preceded|followed)\b",
        r"\bdid .* happen before\b"
    ],
    TaskCategory.TEMPORAL_EVENT_DETECTION: [
        r"\b(when did|timestamp|what second|at what time|start time|end time|duration of)\b"
    ],
    TaskCategory.ACTION_VERIFICATION: [
        r"\b(did the .* (finish|complete|succeed|fail|drop|touch)|was the action)\b",
        r"\b(verify whether|is the person)\b"
    ],
    TaskCategory.MOTION_UNDERSTANDING: [
        r"\b(direction|speed|moving towards|accelerating|fast|slow|rotating|trajectory|left to right)\b",
        r"\bwhich way did\b"
    ],
    TaskCategory.SMALL_OBJECT_RECOGNITION: [
        r"\b(small|tiny|distant|subtle|coin|needle|badge|detail|micro)\b"
    ],
    TaskCategory.AUDIOVISUAL_REASONING: [
        r"\b(sound|hear|audio|voice|speech|music|spoken|noisy|loud|tone|singing)\b"
    ],
    TaskCategory.OBJECT_IDENTIFICATION: [
        r"\b(what object|identify the|what is in the|name the|which car|which animal)\b"
    ],
    TaskCategory.SCENE_UNDERSTANDING: [
        r"\b(describe the scene|where is this|what is happening|summarize|environment|setting|overview)\b"
    ]
}

def classify_query(
    query: str,
    manual_category: Optional[TaskCategory] = None
) -> TaskClassificationResult:
    """
    Classify a natural language question into one of 10 task categories.
    Falls back to manual selection if provided.
    """
    if manual_category is not None:
        reqs = get_evidence_requirements(manual_category)
        return TaskClassificationResult(
            query=query,
            category=manual_category,
            confidence=1.0,
            is_manual_override=True,
            evidence_requirements=reqs,
            rationale=f"User manually specified task category '{manual_category.value}'."
        )

    q_lower = query.lower().strip()
    best_cat = TaskCategory.SCENE_UNDERSTANDING
    max_matches = 0
    matched_pattern = ""

    for cat, patterns in TASK_PATTERNS.items():
        matches = 0
        for pat in patterns:
            if re.search(pat, q_lower):
                matches += 1
                matched_pattern = pat
        if matches > max_matches:
            max_matches = matches
            best_cat = cat

    confidence = 0.85 if max_matches > 0 else 0.40
    rationale = (
        f"Matched pattern '{matched_pattern}' for category '{best_cat.value}'."
        if max_matches > 0 else
        "No specific keywords detected; defaulted to generic scene understanding."
    )

    reqs = get_evidence_requirements(best_cat)
    return TaskClassificationResult(
        query=query,
        category=best_cat,
        confidence=confidence,
        is_manual_override=False,
        evidence_requirements=reqs,
        rationale=rationale
    )
