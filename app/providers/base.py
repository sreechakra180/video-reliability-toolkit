"""
Abstract base class for all VideoLLM provider adapters.
"""
from abc import ABC, abstractmethod
from typing import Optional
from app.providers.models import InferenceRequest, InferenceResponse

class BaseVideoLLMProvider(ABC):
    def __init__(self, model_name: str, api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key

    @abstractmethod
    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """
        Execute multimodal video inference on the target model.
        Logs latency, token usage, cost, and exact response text.
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider credentials and network dependencies are satisfied."""
        pass
