"""
LLM Providers Package - Abstract interface for multiple LLM backends.

Supports:
- Ollama (local inference)
- HuggingFace Inference API (cloud, free tier)

Usage:
    from llm_providers import OllamaProvider, HuggingFaceProvider

    provider = OllamaProvider()  # or HuggingFaceProvider()
    is_available, models = provider.is_available()
    response = provider.generate(prompt, model)
"""

from .base import LLMProvider
from .ollama import OllamaProvider
from .huggingface import HuggingFaceProvider

__all__ = ["LLMProvider", "OllamaProvider", "HuggingFaceProvider"]
__version__ = "1.0.0"
