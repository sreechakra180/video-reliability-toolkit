"""
Provider registry and lifecycle manager.
"""
from typing import Dict, Any, Optional
from app.providers.base import BaseVideoLLMProvider
from app.providers.mock_provider import MockVideoLLMProvider
from app.providers.gemini_provider import GeminiVideoLLMProvider
from app.core.config import settings
from app.core.logging_config import logger

class ProviderManager:
    def __init__(self):
        self._providers: Dict[str, BaseVideoLLMProvider] = {}
        # Always register mock
        self._providers["mock"] = MockVideoLLMProvider()
        # Register Gemini
        self._providers["gemini"] = GeminiVideoLLMProvider()

    def get_provider(self, name: Optional[str] = None) -> BaseVideoLLMProvider:
        prov_name = (name or settings.DEFAULT_PROVIDER).lower()
        if prov_name in self._providers:
            prov = self._providers[prov_name]
            if prov.is_available():
                return prov
            else:
                logger.warning(f"Requested provider '{prov_name}' is not configured. Falling back to 'mock'.")
                return self._providers["mock"]
        
        logger.warning(f"Unknown provider '{name}'. Falling back to 'mock'.")
        return self._providers["mock"]

provider_manager = ProviderManager()
