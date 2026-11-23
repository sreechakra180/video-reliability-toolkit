"""
Baseline Evaluations (Experiments 1, 2, 3).
Executes VideoLLM inference across all degraded videos, evaluates ground truth correctness,
and benchmarks generic video-quality scoring against model confidence.
"""
import os
import sys
import json
import csv
import time
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.core.logging_config import logger
from app.signal_processing.signal_extractor import analyze_video_signal
from app.task_classifier.evidence_requirements import get_evidence_requirements
from app.task_classifier.models import TaskCategory
from app.providers.manager import provider_manager
from app.providers.models import InferenceRequest

def evaluate_baselines():
    manifest_path = settings.DATASETS_DIR / "processed" / "degraded_dataset_manifest.json"
    if not manifest_path.exists():
        logger.info("Manifest not found. Generating degraded dataset first...")
        from experiments.generate_degraded_dataset import generate_benchmark_dataset
        generate_benchmark_dataset()

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    results_dir = ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    provider = provider_manager.get_provider("mock")
    logger.info(f"Running baseline evaluation across {len(manifest)} videos using provider '{provider.model_name}'...")

    eval_records = []

    # Tasks to evaluate: OCR Text Extraction & Event Counting
    tasks_to_test = [
        {
            "category": TaskCategory.OCR_TEXT_EXTRACTION,
            "prompt": "Please read the text string on the banner.",
            "type": "ocr"
        },
        {
            "category": TaskCategory.EVENT_COUNTING,
            "prompt": "How many times does the ball bounce against the walls?",
            "type": "counting"
        }
    ]

    for idx, item in enumerate(manifest):
        if idx % 10 == 0 or idx == len(manifest) - 1:
            print(f"Evaluating baseline [{idx+1}/{len(manifest)}]: {item['video_id']}", flush=True)

        v_path = item["filepath"]
        v_id = item["video_id"]
        src_id = item["source_video_id"]
        gt_text = item["ground_truth_text"]
        gt_bounces = item["ground_truth_bounces"]

        # Extract real signal intelligence features
        sig = analyze_video_signal(v_path, max_frames=30)

        # Baseline 1: Generic Video Quality Metric (proxy based on normalized Laplacian, contrast, and noise)
        # Higher score = higher perceptual quality [0, 1]
        lap_norm = min(1.0, sig.spatial.laplacian_variance / 200.0)
        noise_norm = max(0.0, 1.0 - (sig.spatial.noise_variance / 80.0))
        contrast_norm = min(1.0, sig.spatial.contrast_michelson / 0.8)
        fps_norm = min(1.0, sig.temporal.observed_fps / 30.0)
        generic_quality_score = float(0.35 * lap_norm + 0.25 * noise_norm + 0.20 * contrast_norm + 0.20 * fps_norm)

        for t_cfg in tasks_to_test:
            cat = t_cfg["category"]
            prompt = t_cfg["prompt"]
            task_type = t_cfg["type"]

            req = InferenceRequest(
                video_path=v_path,
                prompt=prompt,
                task_category=cat.value,
                max_frames=16
            )
            inf_resp = provider.generate(req)

            # Evaluate ground-truth correctness
            resp_text = inf_resp.response_text
            is_correct = 0

            if task_type == "ocr":
                # Check if exact ground truth text token appears in response
                if gt_text in resp_text:
                    is_correct = 1
                else:
                    is_correct = 0
            elif task_type == "counting":
                # Check if correct bounce count appears
                if f"exactly {gt_bounces}" in resp_text or f"{gt_bounces} times" in resp_text:
                    is_correct = 1
                else:
                    is_correct = 0

            # Baseline 2: Model-reported confidence
            model_confidence = inf_resp.raw_confidence or 0.50

            record = {
                "video_id": v_id,
                "source_video_id": src_id,
                "transformation": item["transformation"],
                "severity": item["severity"],
                "task_category": cat.value,
                "prompt": prompt,
                "response_text": resp_text,
                "is_correct": is_correct,
                "is_observable": item.get("is_observable", True),
                # Baseline 1 & 2
                "generic_quality_score": round(generic_quality_score, 4),
                "model_confidence": round(model_confidence, 4),
                # Signal metrics
                "observed_fps": sig.temporal.observed_fps,
                "duplication_ratio": sig.temporal.duplication_ratio,
                "laplacian_variance": sig.spatial.laplacian_variance,
                "noise_variance": sig.spatial.noise_variance,
                "contrast": sig.spatial.contrast_michelson,
                "blockiness": sig.spatial.compression_blockiness,
                "flow_magnitude": sig.motion.flow_magnitude_mean,
                "diagnostic_risk_score": sig.diagnostic_risk_score,
                # Telemetry
                "latency_ms": inf_resp.latency_ms,
                "tokens": inf_resp.token_usage.total_tokens if inf_resp.token_usage else 0
            }
            eval_records.append(record)

    # Save to JSON
    json_path = results_dir / "baseline_evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(eval_records, f, indent=2)

    # Save to CSV
    csv_path = results_dir / "baseline_evaluation_results.csv"
    if eval_records:
        keys = list(eval_records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(eval_records)

    logger.info(f"Baseline evaluations complete. Saved {len(eval_records)} evaluated instances to {json_path}")
    return eval_records

if __name__ == "__main__":
    evaluate_baselines()
