"""Stable Diffusion loading and character image generation."""
import time
from typing import Any, Dict, Tuple

import torch
from diffusers import StableDiffusionPipeline

from character_creator.config import (
    DEFAULT_GUIDANCE,
    DEFAULT_HEIGHT,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
    IMAGE_MODEL_ID,
    LOW_VRAM_MODE,
)

def load_image_pipeline(
    model_id: str = IMAGE_MODEL_ID,
    low_vram: bool = LOW_VRAM_MODE,
) -> StableDiffusionPipeline:
    """Load DreamShaper (or another SD 1.5 checkpoint) with optional VRAM optimizations."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty Hugging Face model ID or local path.")

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32

    print(f"Loading {model_id} ({'float16' if has_cuda else 'float32'})...")
    started = time.perf_counter()

    pipeline = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    if has_cuda and low_vram:
        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing()
        # VAE slicing is optional and is not present in every Diffusers build.
        if hasattr(pipeline, "enable_vae_slicing"):
            pipeline.enable_vae_slicing()
        if hasattr(pipeline, "enable_model_cpu_offload"):
            pipeline.enable_model_cpu_offload()
        else:
            pipeline = pipeline.to("cuda")
        print("Low-VRAM optimizations configured.")
    elif has_cuda:
        pipeline = pipeline.to("cuda")
    else:
        pipeline = pipeline.to("cpu")
        print("Warning: CPU generation will be slow.")

    pipeline.set_progress_bar_config(disable=False)
    print(f"Pipeline loaded in {time.perf_counter() - started:.1f}s")
    return pipeline

def fit_prompt_to_token_limit(
    prompt: str,
    tokenizer,
) -> Tuple[str, int, bool]:
    """Return (fitted_text, token_count, was_truncated)."""
    prompt = str(prompt or "").strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    max_length = int(getattr(tokenizer, "model_max_length", 77))
    if max_length <= 0 or max_length > 10000:
        max_length = 77

    full_ids = tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=False,
    ).input_ids
    original_count = len(full_ids)

    if original_count <= max_length:
        return prompt, original_count, False

    truncated = tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )
    fitted_text = tokenizer.decode(
        truncated.input_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return fitted_text, len(truncated.input_ids), True

def make_generator(seed: int):
    """Use a CPU generator for reproducibility across GPU/offload modes."""
    return torch.Generator(device="cpu").manual_seed(int(seed))

def validate_generation_settings(
    width: int,
    height: int,
    steps: int,
    guidance: float,
    seed: int,
) -> None:
    """Validate settings before starting an expensive inference call."""
    if width < 256 or height < 256:
        raise ValueError("Width and height must each be at least 256 pixels.")
    if width % 8 != 0 or height % 8 != 0:
        raise ValueError("Width and height must be divisible by 8.")
    if not 1 <= int(steps) <= 100:
        raise ValueError("Steps must be between 1 and 100.")
    if not 0.0 <= float(guidance) <= 30.0:
        raise ValueError("Guidance must be between 0 and 30.")
    if int(seed) < 0:
        raise ValueError("Seed must be a non-negative integer.")

@torch.inference_mode()
def generate_character_image(
    pipeline: StableDiffusionPipeline,
    prompt_package: Dict[str, Any],
    seed: int = DEFAULT_SEED,
    steps: int = DEFAULT_STEPS,
    guidance: float = DEFAULT_GUIDANCE,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> Dict[str, Any]:
    """Generate one character image and return a UI-friendly result dictionary."""
    if pipeline is None:
        raise ValueError("pipeline is required. Call load_image_pipeline() first.")
    if not isinstance(prompt_package, dict):
        raise TypeError("prompt_package must be a dictionary from build_character_prompt().")

    positive_prompt = prompt_package.get("positive_prompt", "")
    negative_prompt = prompt_package.get("negative_prompt", "")
    if not positive_prompt:
        raise ValueError("prompt_package does not contain a positive_prompt.")

    validate_generation_settings(width, height, steps, guidance, seed)

    final_prompt, positive_tokens, positive_truncated = fit_prompt_to_token_limit(
        positive_prompt, pipeline.tokenizer
    )
    if negative_prompt:
        final_negative, negative_tokens, negative_truncated = fit_prompt_to_token_limit(
            negative_prompt, pipeline.tokenizer
        )
    else:
        final_negative, negative_tokens, negative_truncated = "", 0, False

    started = time.perf_counter()
    output = pipeline(
        prompt=final_prompt,
        negative_prompt=final_negative or None,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        width=int(width),
        height=int(height),
        generator=make_generator(seed),
    )
    elapsed = time.perf_counter() - started

    images = getattr(output, "images", None)
    if not images:
        raise RuntimeError("The diffusion pipeline returned no image.")

    nsfw_flags = getattr(output, "nsfw_content_detected", None)
    return {
        "image": images[0],
        "seed": int(seed),
        "steps": int(steps),
        "guidance": float(guidance),
        "width": int(width),
        "height": int(height),
        "positive_prompt": final_prompt,
        "negative_prompt": final_negative,
        "positive_token_count": positive_tokens,
        "negative_token_count": negative_tokens,
        "positive_prompt_truncated": positive_truncated,
        "negative_prompt_truncated": negative_truncated,
        "elapsed_seconds": elapsed,
        "nsfw_content_detected": (
            nsfw_flags[0] if isinstance(nsfw_flags, list) and nsfw_flags else None
        ),
    }


