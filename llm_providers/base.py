"""
Base abstract class for LLM providers.
Defines the interface that all LLM providers must implement.
"""

from abc import ABC, abstractmethod
from typing import Tuple, List


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def is_available(self) -> Tuple[bool, List[str]]:
        """
        Check if the LLM provider is available and return available models.

        Returns:
            Tuple of (is_available: bool, model_list: List[str])
            - is_available: True if the provider can be used
            - model_list: List of available model identifiers
        """
        pass

    @abstractmethod
    def generate(self, prompt: str, model: str, **kwargs) -> str:
        """
        Generate text response from the LLM.

        Args:
            prompt: The input prompt/question
            model: Model identifier to use
            **kwargs: Provider-specific parameters (temperature, max_tokens, etc.)

        Returns:
            Generated text response or error message
        """
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """
        Get the human-readable name of this provider.

        Returns:
            Provider name for display in UI (e.g., "Ollama (Local)")
        """
        pass

    @abstractmethod
    def get_default_model(self) -> str:
        """
        Get the default model identifier for this provider.

        Returns:
            Default model identifier
        """
        pass
