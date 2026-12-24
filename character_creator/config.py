"""Central configuration for the Custom Character Creator."""
import os
from dotenv import load_dotenv

load_dotenv()

# Stable Diffusion model
IMAGE_MODEL_ID = os.getenv("IMAGE_MODEL_ID", "Lykon/dreamshaper-8")
LOW_VRAM_MODE = os.getenv("LOW_VRAM_MODE", "true").lower() in {"1", "true", "yes"}

# Generation defaults
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "512"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "768"))
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "30"))
DEFAULT_GUIDANCE = float(os.getenv("DEFAULT_GUIDANCE", "7.0"))
DEFAULT_SEED = int(os.getenv("DEFAULT_SEED", "42"))

# OpenAI-compatible LLM endpoint. Defaults are configured for Groq.
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")


