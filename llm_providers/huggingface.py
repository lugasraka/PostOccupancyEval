"""
HuggingFace LLM Provider - Cloud inference using HuggingFace Inference API.
Supports free tier (rate limited) and authenticated tier with API token.
"""

import requests
import os
from typing import Tuple, List, Optional
from .base import LLMProvider


class HuggingFaceProvider(LLMProvider):
    """
    Provider for HuggingFace Inference API (cloud-based).
    Supports free tier with rate limits and optional API token for higher limits.
    """

    # Free models available on hf-inference provider
    # Note: Large models like Llama require paid providers
    DEFAULT_MODELS = {
        "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
        "llama-3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
        "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
        "smollm-3b": "HuggingFaceTB/SmolLM3-3B",
    }

    def __init__(self, api_token: Optional[str] = None):
        """
        Initialize HuggingFace provider.

        Args:
            api_token: Optional HuggingFace API token for higher rate limits.
                      Falls back to HF_API_TOKEN environment variable.
                      Get free token at: https://huggingface.co/settings/tokens
        """
        self.api_token = api_token or os.getenv("HF_API_TOKEN")
        self.base_url = "https://router.huggingface.co/v1/chat/completions"
        self.default_model = self.DEFAULT_MODELS["llama-3.2-3b"]

    def is_available(self) -> Tuple[bool, List[str]]:
        """
        Check HuggingFace API availability.

        Always returns True to allow user to try the service.
        Any errors will be shown when actually generating text.

        Returns:
            (True, [model_ids]) - HuggingFace is always marked as available
        """
        # Always return True - errors will be shown during actual generation
        # This allows the user to configure tokens and try the service
        return True, list(self.DEFAULT_MODELS.values())

    def generate(self, prompt: str, model: str, **kwargs) -> str:
        """
        Generate text using HuggingFace Inference API (OpenAI-compatible).

        Args:
            prompt: Input text prompt
            model: Full HuggingFace model ID (e.g., "meta-llama/Llama-3.2-3B-Instruct")
            **kwargs: Optional parameters
                - temperature (float): 0.0 to 1.0, default 0.7
                - max_tokens (int): Maximum response length, default 500

        Returns:
            Generated text or error message

        Common Error Codes:
            - 503: Model is loading (first request can take 20-30 seconds)
            - 429: Rate limit exceeded
            - 400: Model not supported by the inference provider
        """
        temperature = kwargs.get("temperature", 0.7)
        max_tokens = kwargs.get("max_tokens", 500)

        headers = self._get_headers()

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            response = requests.post(self.base_url, headers=headers, json=payload, timeout=60)

            # Success
            if response.status_code == 200:
                result = response.json()

                # OpenAI-compatible format: choices[0].message.content
                if "choices" in result and len(result["choices"]) > 0:
                    message = result["choices"][0].get("message", {})
                    return message.get("content", "No response generated.")

                return str(result)

            # Model is loading (common on first request)
            elif response.status_code == 503:
                return "Error: Model is loading. Please wait 20-30 seconds and try again. (This is normal on first use)"

            # Rate limit exceeded
            elif response.status_code == 429:
                if self.api_token:
                    return "Error: Rate limit exceeded even with API token. Please wait 60 seconds."
                else:
                    return "Error: Rate limit exceeded. Wait 60 seconds or add HF_API_TOKEN for higher limits."

            # Authentication error
            elif response.status_code == 401:
                return "Error: Invalid HuggingFace API token. Check your HF_API_TOKEN configuration."

            # Other HTTP errors
            else:
                error_msg = response.text[:200] if response.text else "Unknown error"
                return f"Error: HTTP {response.status_code} - {error_msg}"

        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model may be loading or experiencing high traffic. Try again in 30 seconds."

        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to HuggingFace API. Check your internet connection."

        except Exception as e:
            return f"Error: {str(e)}"

    def _get_headers(self) -> dict:
        """
        Build HTTP headers for HuggingFace API request.

        Includes authentication header if API token is configured.

        Returns:
            Dictionary of HTTP headers
        """
        headers = {"Content-Type": "application/json"}

        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        return headers

    def get_provider_name(self) -> str:
        """
        Get provider display name.

        Returns:
            "HuggingFace (Authenticated)" if token is set
            "HuggingFace (Free Tier)" otherwise
        """
        token_status = " (Authenticated)" if self.api_token else " (Free Tier)"
        return f"HuggingFace{token_status}"

    def get_default_model(self) -> str:
        """Return default HuggingFace model."""
        return self.default_model
