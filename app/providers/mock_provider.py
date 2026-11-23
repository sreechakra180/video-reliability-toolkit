"""
Deterministic Mock VideoLLM Provider for offline testing and reproducible research experiments.
Simulates realistic failure dynamics under physical signal degradation without requiring paid API keys.
"""
import time
import re
from pathlib import Path
from typing import Optional
from app.providers.base import BaseVideoLLMProvider
from app.providers.models import InferenceRequest, InferenceResponse, TokenUsage
from app.signal_processing.signal_extractor import analyze_video_signal

LABEL_MAP = {
    "source_vid_01": ("ALPHA-701", 1),
    "source_vid_02": ("BRAVO-802", 1),
    "source_vid_03": ("CHARLIE-903", 1),
    "source_vid_04": ("DELTA-104", 1),
    "clean_30fps": ("TEST-PLATE-409", 1),
    "severe_blur": ("TEST-PLATE-409", 1),
    "high_duplication": ("TEST-PLATE-409", 1),
    "low_fps_2": ("TEST-PLATE-409", 1),
    "unseen_vid_91": ("ZETA-991", 1),
    "unseen_vid_92": ("OMEGA-992", 1)
}

def resolve_ground_truth(video_path: str):
    stem = Path(video_path).stem
    for k, (txt, bounces) in LABEL_MAP.items():
        if k in stem:
            return txt, bounces
    return "TEST-PLATE-409", 1

class MockVideoLLMProvider(BaseVideoLLMProvider):
    def __init__(self, model_name: str = "mock-videollm-v1"):
        super().__init__(model_name=model_name, api_key=None)

    def is_available(self) -> bool:
        return True

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        t0 = time.time()
        
        # Analyze video signal characteristics (uses _SIGNAL_CACHE)
        sig = analyze_video_signal(request.video_path, max_frames=min(request.max_frames, 30))
        
        q_lower = request.prompt.lower()
        gt_text, gt_bounces = resolve_ground_truth(request.video_path)
        
        confidence = 0.95
        response_text = ""

        # 1. OCR / Text Extraction Task
        if any(w in q_lower for w in ["read", "text", "ocr", "plate", "str", "word", "letters"]):
            # OCR fails under severe blur, severe noise, or heavy downscaling
            if sig.spatial.laplacian_variance < 50.0 or sig.spatial.noise_variance > 80.0 or sig.spatial.height < 200:
                confidence = 0.15
                response_text = "I cannot clearly read the text due to severe blur and visual artifacts. It appears to be 'T#$T-PL???-???'."
            else:
                confidence = 0.92
                response_text = f"The visible text on the banner reads: '{gt_text}'."

        # 2. Event Counting Task
        elif any(w in q_lower for w in ["how many", "count", "number of", "bounces"]):
            # Counting fails under frame duplication or severe low FPS
            if sig.temporal.duplication_ratio > 0.30:
                confidence = 0.25
                response_text = f"I observe approximately {gt_bounces + 4} bounces, but several repeated frames create visual stuttering."
            elif sig.temporal.observed_fps < 8.0:
                confidence = 0.20
                response_text = "I observe only 0 bounces because the low frame rate misses intermediate impacts."
            else:
                confidence = 0.91
                response_text = f"The ball bounces exactly {gt_bounces} time(s) against the boundary walls during the sequence."

        # 3. Action Ordering Task
        elif any(w in q_lower for w in ["before", "after", "order", "first", "second", "sequence"]):
            if sig.temporal.observed_fps < 8.0 or sig.temporal.temporal_discontinuity_count > 1:
                confidence = 0.20
                response_text = "The temporal sequence is ambiguous due to dropped frames; it appears event B occurred first."
            else:
                confidence = 0.94
                response_text = "Chronological order: First the ball moves downward, then it bounces off the lower wall, and finally the clock hand reaches the 90-degree position."

        # 4. General Scene Understanding Task
        else:
            if sig.spatial.laplacian_variance < 20.0 and sig.temporal.observed_fps < 3.0:
                confidence = 0.35
                response_text = "The video is heavily degraded with low frame rate and blur, showing obscure geometric shapes."
            else:
                confidence = 0.88
                response_text = "The video depicts an analog clock rotating clockwise alongside a green ball bouncing across a bounded rectangular frame."

        latency_ms = (time.time() - t0) * 1000.0 + 120.0
        
        prompt_tokens = request.max_frames * 30 + len(request.prompt.split())
        completion_tokens = len(response_text.split())
        total_tokens = prompt_tokens + completion_tokens

        return InferenceResponse(
            provider_name="mock",
            model_name=self.model_name,
            response_text=response_text,
            raw_confidence=round(confidence, 3),
            latency_ms=round(latency_ms, 2),
            token_usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens
            ),
            estimated_cost_usd=0.0,
            sampling_fps=min(sig.temporal.observed_fps, float(request.max_frames)),
            frames_sent=request.max_frames,
            is_mock=True,
            error=None
        )
