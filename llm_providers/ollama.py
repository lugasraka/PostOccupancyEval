"""
Ollama LLM Provider - Local inference using Ollama.
"""

import requests
from typing import Tuple, List
from .base import LLMProvider


class OllamaProvider(LLMProvider):
    """
    Provider for Ollama local LLM inference.
    Ollama must be installed and running on localhost.
    """

    def __init__(self, base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama provider.

        Args:
            base_url: Base URL for Ollama API (default: http://localhost:11434)
        """
        self.base_url = base_url
        self.default_model = "llama3.2"

    def is_available(self) -> Tuple[bool, List[str]]:
        """
        Check if Ollama is running and return available models.

        Returns:
            (True, [model_names]) if Ollama is available
            (False, []) if Ollama is not running
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]
                return True, model_names
            return False, []
        except Exception:
            return False, []

    def generate(self, prompt: str, model: str, **kwargs) -> str:
        """
        Generate text using Ollama local LLM.

        Args:
            prompt: Input text prompt
            model: Ollama model name (e.g., "llama3.2", "mistral")
            **kwargs: Optional parameters
                - temperature (float): 0.0 to 1.0, default 0.7
                - max_tokens (int): Maximum response length, default 500

        Returns:
            Generated text or error message
        """
        temperature = kwargs.get("temperature", 0.7)
        max_tokens = kwargs.get("max_tokens", 500)

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                },
                timeout=60
            )

            if response.status_code == 200:
                return response.json().get("response", "No response generated.")
            return f"Error: HTTP {response.status_code}"

        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model may be loading (first use can take 1-2 minutes)."
        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to Ollama. Is Ollama running on localhost:11434?"
        except Exception as e:
            return f"Error connecting to Ollama: {str(e)}"

    def get_provider_name(self) -> str:
        """Return provider display name."""
        return "Ollama (Local)"

    def get_default_model(self) -> str:
        """Return default Ollama model."""
        return self.default_model
