"""
Batch Degraded Dataset Generator (Experiment 1 Preparation).
Generates multi-source synthetic videos and applies controlled physical degradations with deterministic seeds.
"""
import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.core.logging_config import logger
from datasets.synthetic.generate_synthetic_suite import create_synthetic_clock_video
from app.degradation.laboratory import DegradationLaboratory
from app.degradation.models import DegradationType, DegradationConfig

def generate_benchmark_dataset() -> List[Dict[str, Any]]:
    raw_dir = settings.DATASETS_DIR / "raw"
    proc_dir = settings.DATASETS_DIR / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    lab = DegradationLaboratory(output_dir=str(proc_dir))

    # 1. Create 4 independent source videos
    source_configs = [
        {"name": "source_vid_01.mp4", "text": "ALPHA-701", "dur": 2.0, "fps": 30.0},
        {"name": "source_vid_02.mp4", "text": "BRAVO-802", "dur": 2.0, "fps": 30.0},
        {"name": "source_vid_03.mp4", "text": "CHARLIE-903", "dur": 2.0, "fps": 30.0},
        {"name": "source_vid_04.mp4", "text": "DELTA-104", "dur": 2.0, "fps": 30.0},
    ]

    sources = []
    for cfg in source_configs:
        p = raw_dir / cfg["name"]
        if not p.exists():
            meta = create_synthetic_clock_video(
                output_path=str(p),
                fps=cfg["fps"],
                duration_sec=cfg["dur"],
                text_label=cfg["text"]
            )
        else:
            meta = {"filepath": str(p), "text_label": cfg["text"], "total_bounces": 3}
        sources.append(meta)

    # 2. Define degradation grid
    transformations = [
        (DegradationType.FPS_REDUCTION, [0.25, 0.60, 0.90]),
        (DegradationType.FRAME_DUPLICATION, [0.25, 0.55, 0.80]),
        (DegradationType.GAUSSIAN_BLUR, [0.30, 0.65, 0.95]),
        (DegradationType.GAUSSIAN_NOISE, [0.25, 0.60, 0.90]),
        (DegradationType.DOWNSCALING, [0.30, 0.65, 0.85]),
        (DegradationType.FRAME_DROPPING_RANDOM, [0.25, 0.55, 0.80]),
    ]

    manifest = []
    # Include pristine sources in manifest
    for s in sources:
        manifest.append({
            "video_id": Path(s["filepath"]).name,
            "source_video_id": Path(s["filepath"]).name,
            "filepath": s["filepath"],
            "transformation": "pristine",
            "severity": 0.0,
            "ground_truth_text": s["text_label"],
            "ground_truth_bounces": s.get("total_bounces", 3),
            "is_observable": True,
            "seed": 42
        })

    # Apply transformations across all source videos
    total_degraded = 0
    for s in sources:
        src_path = s["filepath"]
        src_id = Path(src_path).name

        for trans_type, severities in transformations:
            for sev in severities:
                seed = 1000 + int(sev * 100) + hash(src_id) % 500
                deg_cfg = DegradationConfig(
                    transformation_type=trans_type,
                    severity=sev,
                    seed=abs(seed)
                )
                try:
                    res = lab.apply_degradation(src_path, deg_cfg)
                    manifest.append({
                        "video_id": res.degraded_video_id,
                        "source_video_id": src_id,
                        "filepath": res.degraded_filepath,
                        "transformation": res.transformation_type,
                        "severity": res.severity,
                        "ground_truth_text": s["text_label"],
                        "ground_truth_bounces": s.get("total_bounces", 3),
                        "is_observable": res.is_evidence_observable,
                        "unobservable_reason": res.unobservable_reason,
                        "seed": res.seed
                    })
                    total_degraded += 1
                except Exception as e:
                    logger.warning(f"Failed degradation {trans_type} on {src_id}: {e}")

    manifest_path = proc_dir / "degraded_dataset_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Dataset generation complete. Total records: {len(manifest)} ({total_degraded} degraded, {len(sources)} pristine).")
    return manifest

if __name__ == "__main__":
    generate_benchmark_dataset()
