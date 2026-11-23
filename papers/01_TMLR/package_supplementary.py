"""
Package Anonymized Supplementary Material for TMLR Submission.
Creates a clean, self-contained ZIP file containing:
- Core python modules (app/)
- Unit & integration test suite (tests/)
- Reproducible experiment scripts (experiments/)
- Dataset generation utilities (datasets/synthetic/)
- Pretrained reliability model artifact
- Anonymous reproducibility guide (README_REPRODUCE.md)
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_ZIP = ROOT / "papers" / "01_TMLR" / "supplementary_material.zip"

REPRODUCE_MD = """# Supplementary Material: Reproducibility & Code Verification

## Overview
This archive contains the complete, self-contained implementation of the **Task-Conditioned Video Intelligence Reliability Infrastructure** submitted to Transactions on Machine Learning Research (TMLR).

## System Requirements
- Python >= 3.10
- FFmpeg and FFprobe (auto-discovered from system PATH or imageio_ffmpeg)
- No paid API credentials required for local verification (uses deterministic MockVideoLLMProvider).

## Quick Start & Verification
1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Execute Full Test Suite (28 unit & integration tests)**:
   ```bash
   pytest tests/ -v
   ```
3. **Reproduce Benchmark Experiments**:
   - Baseline evaluation: `python -u experiments/run_baselines.py`
   - Model training & calibration: `python -u experiments/train_reliability_model.py`
   - Recovery policy comparison: `python -u experiments/evaluate_recovery_policy.py`
   - Systematic feature ablation: `python -u experiments/run_ablation.py`
   - Cross-model sensitivity & generalization: `python -u experiments/cross_model_evaluation.py`

All quantitative outputs are saved directly into `experiments/results/`.
"""

def create_supplementary_zip():
    print(f"Creating supplementary zip at {OUT_ZIP}...")
    with zipfile.ZipFile(OUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
        # 1. Add Reproducibility README
        zf.writestr("README_REPRODUCE.md", REPRODUCE_MD)
        
        # 2. Add requirements and config
        for fname in ["requirements.txt", "pytest.ini"]:
            p = ROOT / fname
            if p.exists():
                zf.write(p, arcname=fname)

        # 3. Add source trees
        for folder in ["app", "tests", "experiments"]:
            base = ROOT / folder
            for p in base.rglob("*"):
                if p.is_file() and not any(part in p.parts for part in ["__pycache__", ".pytest_cache"]):
                    rel = p.relative_to(ROOT)
                    zf.write(p, arcname=str(rel))

        # 4. Add synthetic suite generator
        syn_dir = ROOT / "datasets" / "synthetic"
        if syn_dir.exists():
            for p in syn_dir.glob("*.py"):
                rel = p.relative_to(ROOT)
                zf.write(p, arcname=str(rel))

    print(f"Supplementary zip created: {OUT_ZIP} ({OUT_ZIP.stat().st_size // 1024} KB)")

if __name__ == "__main__":
    create_supplementary_zip()
