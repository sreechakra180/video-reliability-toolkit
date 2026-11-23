"""
Google Gemini Multimodal API Adapter.
Handles real multimodal video inference, tracking tokens, latency, and cost telemetry.
"""
import os
import time
import base64
from typing import Optional
from pathlib import Path
import requests
import cv2

from app.core.config import settings
from app.core.logging_config import logger
from app.providers.base import BaseVideoLLMProvider
from app.providers.models import InferenceRequest, InferenceResponse, TokenUsage
from app.ingestion.frame_extractor import extract_frames

# Pricing per million tokens (Gemini 1.5 Flash reference pricing)
PRICE_PER_M_INPUT_TOKENS = 0.075
PRICE_PER_M_OUTPUT_TOKENS = 0.30

class GeminiVideoLLMProvider(BaseVideoLLMProvider):
    def __init__(self, model_name: str = "gemini-1.5-flash", api_key: Optional[str] = None):
        key = api_key or os.getenv("GEMINI_API_KEY") or settings.GEMINI_API_KEY
        super().__init__(model_name=model_name, api_key=key)

    def is_available(self) -> bool:
        return bool(self.api_key and len(self.api_key.strip()) > 5)

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        if not self.is_available():
            return InferenceResponse(
                provider_name="gemini",
                model_name=self.model_name,
                response_text="Error: GEMINI_API_KEY is not configured.",
                raw_confidence=None,
                latency_ms=0.0,
                token_usage=None,
                estimated_cost_usd=None,
                sampling_fps=0.0,
                frames_sent=0,
                is_mock=False,
                error="GEMINI_API_KEY missing. Configure the environment variable to enable live Gemini inference."
            )

        t0 = time.time()
        frames, timestamps, _ = extract_frames(request.video_path, max_frames=request.max_frames)
        
        # Prepare parts: base64-encoded frames followed by prompt
        parts = []
        for f in frames:
            # Resize frame to standard VLM dimension (e.g. 512x512) for bandwidth efficiency
            resized = cv2.resize(f, (512, 512))
            _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64_img = base64.b64encode(buf).decode("utf-8")
            parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": b64_img
                }
            })
            
        parts.append({"text": request.prompt})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": 1024
            }
        }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        
        try:
            resp = requests.post(url, json=payload, timeout=45)
            latency_ms = (time.time() - t0) * 1000.0

            if resp.status_code != 200:
                err_msg = f"Gemini API HTTP {resp.status_code}: {resp.text}"
                logger.error(err_msg)
                return InferenceResponse(
                    provider_name="gemini",
                    model_name=self.model_name,
                    response_text=f"API Error: {err_msg}",
                    latency_ms=round(latency_ms, 2),
                    sampling_fps=len(frames) / 2.0,
                    frames_sent=len(frames),
                    is_mock=False,
                    error=err_msg
                )

            data = resp.json()
            candidates = data.get("candidates", [])
            response_text = ""
            if candidates and "content" in candidates[0]:
                c_parts = candidates[0]["content"].get("parts", [])
                response_text = "".join(p.get("text", "") for p in c_parts)

            # Extract real token usage
            usage = data.get("usageMetadata", {})
            p_tokens = usage.get("promptTokenCount", len(frames) * 258)
            c_tokens = usage.get("candidatesTokenCount", len(response_text.split()))
            tot_tokens = usage.get("totalTokenCount", p_tokens + c_tokens)

            cost = (p_tokens / 1_000_000.0) * PRICE_PER_M_INPUT_TOKENS + (c_tokens / 1_000_000.0) * PRICE_PER_M_OUTPUT_TOKENS

            return InferenceResponse(
                provider_name="gemini",
                model_name=self.model_name,
                response_text=response_text,
                raw_confidence=0.90,  # Gemini doesn't expose categorical softmax
                latency_ms=round(latency_ms, 2),
                token_usage=TokenUsage(
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    total_tokens=tot_tokens
                ),
                estimated_cost_usd=round(cost, 6),
                sampling_fps=round(len(frames) / 2.0, 2),
                frames_sent=len(frames),
                is_mock=False,
                error=None
            )

        except Exception as e:
            latency_ms = (time.time() - t0) * 1000.0
            logger.error(f"Gemini call exception: {e}")
            return InferenceResponse(
                provider_name="gemini",
                model_name=self.model_name,
                response_text=f"Connection Exception: {e}",
                latency_ms=round(latency_ms, 2),
                sampling_fps=0.0,
                frames_sent=0,
                is_mock=False,
                error=str(e)
            )
