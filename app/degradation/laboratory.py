"""
Controlled Video Degradation Laboratory.
Implements 13 deterministic, reproducible physical video transformations with seed recording
and ground-truth evidence observability tracking.
"""
import os
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from app.core.config import get_ffmpeg_path, settings
from app.core.logging_config import logger
from app.degradation.models import DegradationType, DegradationConfig, DegradationResult
from app.ingestion.frame_extractor import extract_frames

class DegradationLaboratory:
    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir or (settings.DATASETS_DIR / "processed"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def apply_degradation(
        self,
        input_video_path: str,
        config: DegradationConfig,
        output_filename: Optional[str] = None
    ) -> DegradationResult:
        """
        Execute deterministic transformation on video and write output with ground truth metadata.
        """
        in_path = Path(input_video_path).resolve()
        if not in_path.exists():
            raise FileNotFoundError(f"Source video not found: {input_video_path}")

        # Set random seed
        rng = np.random.RandomState(config.seed)

        # Decode frames
        frames, timestamps, extraction_meta = extract_frames(str(in_path))
        if not frames:
            raise RuntimeError(f"Could not extract frames from {input_video_path}")

        orig_fps = extraction_meta.observed_fps or 30.0
        h, w = frames[0].shape[:2]
        
        # Output setup
        if not output_filename:
            t_name = config.transformation_type.value
            sev = int(config.severity * 100)
            output_filename = f"{in_path.stem}_{t_name}_s{sev}_seed{config.seed}.mp4"
        out_filepath = self.output_dir / output_filename

        trans_type = config.transformation_type
        params = config.parameters
        sev = config.severity

        processed_frames: List[np.ndarray] = []
        out_fps = orig_fps
        is_observable = True
        unobservable_reason = None

        # 1. FPS Reduction
        if trans_type == DegradationType.FPS_REDUCTION:
            target_fps = float(params.get("target_fps", max(1.0, orig_fps * (1.0 - sev * 0.9))))
            step = max(1, int(round(orig_fps / target_fps)))
            processed_frames = [frames[i] for i in range(0, len(frames), step)]
            out_fps = target_fps
            if target_fps < 3.0:
                is_observable = False
                unobservable_reason = f"FPS reduced to {target_fps:.1f} (temporal sub-sampling destroyed intermediate sub-second transitions)"

        # 2. Random Frame Dropping
        elif trans_type == DegradationType.FRAME_DROPPING_RANDOM:
            drop_prob = float(params.get("drop_prob", sev * 0.7))
            for f in frames:
                if rng.rand() >= drop_prob:
                    processed_frames.append(f)
            if not processed_frames:
                processed_frames = [frames[0]]
            if drop_prob > 0.5:
                is_observable = False
                unobservable_reason = f"Random frame drop rate of {drop_prob*100:.1f}% destroyed continuous event sequence"

        # 3. Burst Frame Dropping
        elif trans_type == DegradationType.FRAME_DROPPING_BURST:
            burst_len = int(params.get("burst_len", max(2, int(sev * len(frames) * 0.5))))
            start_idx = rng.randint(0, max(1, len(frames) - burst_len))
            for i, f in enumerate(frames):
                if not (start_idx <= i < start_idx + burst_len):
                    processed_frames.append(f)
            if not processed_frames:
                processed_frames = [frames[0]]
            is_observable = False
            unobservable_reason = f"Burst drop of {burst_len} consecutive frames excised the core action interval"

        # 4. Frame Duplication
        elif trans_type == DegradationType.FRAME_DUPLICATION:
            dup_ratio = float(params.get("dup_ratio", max(0.1, sev * 0.8)))
            last_f = frames[0]
            for f in frames:
                if rng.rand() < dup_ratio:
                    processed_frames.append(last_f)
                else:
                    processed_frames.append(f)
                    last_f = f

        # 5. Motion Blur (Directional)
        elif trans_type == DegradationType.MOTION_BLUR:
            kernel_size = int(params.get("kernel_size", max(3, int(sev * 35)) | 1))  # must be odd
            angle_deg = float(params.get("angle_deg", rng.uniform(0, 180)))
            
            # Construct directional motion blur kernel
            k = np.zeros((kernel_size, kernel_size), dtype=np.float32)
            c = kernel_size // 2
            rad = np.radians(angle_deg)
            for r in range(kernel_size):
                dx = int(np.round((r - c) * np.cos(rad)))
                dy = int(np.round((r - c) * np.sin(rad)))
                kx = min(kernel_size - 1, max(0, c + dx))
                ky = min(kernel_size - 1, max(0, c + dy))
                k[ky, kx] = 1.0
            k /= (np.sum(k) or 1.0)

            for f in frames:
                processed_frames.append(cv2.filter2D(f, -1, k))
            if kernel_size > 21:
                is_observable = False
                unobservable_reason = f"Severe motion blur (kernel {kernel_size}) illegible for small-text or fine-grained interaction"

        # 6. Gaussian Blur
        elif trans_type == DegradationType.GAUSSIAN_BLUR:
            ksize = int(params.get("ksize", max(3, int(sev * 31)) | 1))
            sigma = float(params.get("sigma", max(0.5, sev * 10.0)))
            for f in frames:
                processed_frames.append(cv2.GaussianBlur(f, (ksize, ksize), sigma))
            if sigma > 6.0:
                is_observable = False
                unobservable_reason = f"Extreme Gaussian blur (sigma {sigma:.1f}) obliterated spatial high frequencies"

        # 7. Downscaling
        elif trans_type == DegradationType.DOWNSCALING:
            scale = float(params.get("scale", max(0.1, 1.0 - sev * 0.85)))
            target_w = max(16, int(w * scale))
            target_h = max(16, int(h * scale))
            for f in frames:
                down = cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_AREA)
                # scale back to original canvas for standard container consistency
                up = cv2.resize(down, (w, h), interpolation=cv2.INTER_NEAREST)
                processed_frames.append(up)
            if scale < 0.25:
                is_observable = False
                unobservable_reason = f"Downscaling to {scale*100:.1f}% resolution annihilated small text and fine objects"

        # 8. Brightness Perturbation
        elif trans_type == DegradationType.BRIGHTNESS:
            shift = int(params.get("shift", int((sev - 0.5) * 200)))
            for f in frames:
                processed_frames.append(cv2.convertScaleAbs(f, alpha=1.0, beta=shift))
            if abs(shift) > 90:
                is_observable = False
                unobservable_reason = f"Extreme brightness shift ({shift}) caused sensor saturation/blackout"

        # 9. Contrast Perturbation
        elif trans_type == DegradationType.CONTRAST:
            alpha = float(params.get("alpha", max(0.1, 1.0 - sev * 0.9)))
            for f in frames:
                processed_frames.append(cv2.convertScaleAbs(f, alpha=alpha, beta=0))
            if alpha < 0.2:
                is_observable = False
                unobservable_reason = f"Severe contrast compression (alpha {alpha:.2f}) destroyed visual dynamic range"

        # 10. Gaussian Noise
        elif trans_type == DegradationType.GAUSSIAN_NOISE:
            std = float(params.get("std", sev * 60.0))
            for f in frames:
                noise = rng.normal(0, std, f.shape).astype(np.float32)
                noisy = np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                processed_frames.append(noisy)
            if std > 45.0:
                is_observable = False
                unobservable_reason = f"Severe additive Gaussian noise (sigma {std:.1f}) obscured spatial patterns"

        # 11. Camera Shake (Geometric affine jitter)
        elif trans_type == DegradationType.CAMERA_SHAKE:
            max_jitter = float(params.get("max_jitter", sev * 30.0))
            for f in frames:
                tx = rng.uniform(-max_jitter, max_jitter)
                ty = rng.uniform(-max_jitter, max_jitter)
                angle = rng.uniform(-max_jitter * 0.2, max_jitter * 0.2)
                M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                M[0, 2] += tx
                M[1, 2] += ty
                shaken = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                processed_frames.append(shaken)

        # 12. Compression (H.264 CRF variation via temporary video write)
        elif trans_type == DegradationType.COMPRESSION:
            crf = int(params.get("crf", min(51, int(18 + sev * 33))))
            # Write frames and compress
            temp_raw = self.output_dir / f"temp_{output_filename}"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(temp_raw), fourcc, out_fps, (w, h))
            for f in frames:
                writer.write(f)
            writer.release()

            # Compress using ffmpeg
            ffmpeg_bin = get_ffmpeg_path()
            cmd = [
                ffmpeg_bin, "-y", "-i", str(temp_raw),
                "-c:v", "libx264", "-crf", str(crf),
                "-preset", "veryfast", str(out_filepath)
            ]
            subprocess.run(cmd, capture_output=True, timeout=30)
            if temp_raw.exists():
                temp_raw.unlink()

            if crf >= 45:
                is_observable = False
                unobservable_reason = f"Excessive H.264 compression (CRF {crf}) created blocking artifacts destroying evidence"

            return DegradationResult(
                original_video_id=in_path.name,
                original_filepath=str(in_path),
                degraded_video_id=out_filepath.name,
                degraded_filepath=str(out_filepath),
                transformation_type=trans_type.value,
                severity=sev,
                parameters={"crf": crf},
                seed=config.seed,
                is_evidence_observable=is_observable,
                unobservable_reason=unobservable_reason,
                output_fps=out_fps,
                output_frames=len(frames)
            )

        # Default fallback
        else:
            processed_frames = frames

        # Write output frames
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_filepath), fourcc, out_fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {out_filepath}")

        for pf in processed_frames:
            writer.write(pf)
        writer.release()

        return DegradationResult(
            original_video_id=in_path.name,
            original_filepath=str(in_path),
            degraded_video_id=out_filepath.name,
            degraded_filepath=str(out_filepath),
            transformation_type=trans_type.value,
            severity=sev,
            parameters=params,
            seed=config.seed,
            is_evidence_observable=is_observable,
            unobservable_reason=unobservable_reason,
            output_fps=round(out_fps, 2),
            output_frames=len(processed_frames)
        )
