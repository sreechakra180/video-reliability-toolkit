"""
Pydantic data models for VideoLLM providers and inference requests/responses.
"""
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field

class InferenceRequest(BaseModel):
    video_path: str
    prompt: str
    task_category: Optional[str] = None
    max_frames: int = Field(default=16, description="Number of sample frames sent to the model")
    temperature: float = Field(default=0.0, description="Sampling temperature")
    system_instruction: Optional[str] = None

class TokenUsage(BaseModel):
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

class InferenceResponse(BaseModel):
    provider_name: str
    model_name: str
    response_text: str
    raw_confidence: Optional[float] = Field(
        None, description="Model-reported softmax probability or logit confidence if exposed by the API"
    )
    latency_ms: float
    token_usage: Optional[TokenUsage] = None
    estimated_cost_usd: Optional[float] = None
    sampling_fps: float
    frames_sent: int
    is_mock: bool = False
    error: Optional[str] = None
