"""
Configuration for EcoVoice LLM providers.
Environment variables can override defaults.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Centralized configuration for EcoVoice application."""

    # Ollama Configuration
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_DEFAULT_MODEL = os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.2")

    # HuggingFace Configuration
    HF_API_TOKEN = os.getenv("HF_API_TOKEN", None)
    HF_DEFAULT_MODEL = os.getenv(
        "HF_DEFAULT_MODEL",
        "meta-llama/Llama-3.2-3B-Instruct"
    )

    # LLM Generation Parameters
    DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "500"))

    # Provider Preferences
    DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "Ollama (Local)")

    # Application Settings
    APP_TITLE = "EcoVoice - Post-Occupancy Evaluation"
    APP_VERSION = "2.0 (Phase 2)"


# Streamlit Secrets integration (for cloud deployment)
try:
    import streamlit as st
    # Check if secrets exist and contain llm config
    try:
        if hasattr(st, 'secrets') and 'llm' in st.secrets:
            # Override with Streamlit secrets if available
            if 'hf_api_token' in st.secrets['llm']:
                Config.HF_API_TOKEN = st.secrets['llm']['hf_api_token']
            if 'default_provider' in st.secrets['llm']:
                Config.DEFAULT_PROVIDER = st.secrets['llm']['default_provider']
    except Exception:
        pass  # No secrets file, use .env values
except ImportError:
    pass  # Streamlit not available (e.g., in tests)
