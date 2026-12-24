"""LLM-powered conversion of questionnaire answers into image prompts."""
import json
from typing import Any, Dict, Optional

from openai import OpenAI

from character_creator.character_questions import FIELD_LABELS, normalize_character_answers
from character_creator.config import DEFAULT_LLM_MODEL, LLM_API_KEY, LLM_BASE_URL

CHARACTER_PROMPT_TEMPLATE = (
    "{subject}; {appearance}; {wardrobe}; {pose}; {art_direction}; {background}; "
    "single character, {framing}, clear silhouette, coherent anatomy, detailed character design"
)

SYSTEM_PROMPT = """
You are an expert character-concept-art prompt writer. Convert the user's character
questionnaire into compact, precise text-to-image instructions for a Stable Diffusion 1.5 model.

Rules:
1. Preserve every supplied physical trait and requested design detail accurately.
2. Do not infer ethnicity, personality, body shape, facial features, or cultural clothing
   from sex/gender presentation or skin tone.
3. Do not invent unspecified physical traits. You may use neutral composition and lighting
   language where useful.
4. Keep the character as one clearly visible subject. Avoid multiple people, collages,
   labels, typography, signatures, and watermarks.
5. Resolve contradictions only when possible without changing the user's intent; otherwise
   choose the most literal interpretation.
6. Use short, visual phrases rather than a story or explanation. Keep the final positive
   prompt concise enough for a CLIP-based Stable Diffusion 1.5 text encoder.
7. Return valid JSON only. No Markdown fences and no text outside the JSON object.

Return this exact JSON structure:
{
  "character_summary": "One short sentence describing the requested character.",
  "subject": "Who the character is; include the age only if provided.",
  "appearance": "Hair, skin tone, eyes, face, body, and other supplied physical details.",
  "wardrobe": "Clothing and accessories, using only supplied details.",
  "pose": "Pose, expression, and requested framing.",
  "art_direction": "Art style, color palette, and visual treatment.",
  "background": "Requested background or environment.",
  "negative_prompt": "A concise list of visual defects and unwanted elements."
}
"""

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted anatomy, extra limbs, extra fingers, "
    "malformed hands, duplicate character, text, watermark, logo"
)

def create_llm_client() -> tuple[OpenAI, str]:
    """Create an OpenAI-compatible client, configured for Groq by default."""
    if not LLM_API_KEY:
        raise RuntimeError(
            "LLM_API_KEY is missing. Add your Groq API key to the .env file."
        )

    client = OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL or None,
    )
    return client, DEFAULT_LLM_MODEL

def _parse_json_object(content: str) -> Dict[str, Any]:
    """Parse a JSON object, tolerating accidental Markdown code fences."""
    if not content or not content.strip():
        raise ValueError("The LLM returned an empty response.")

    cleaned = content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"The LLM did not return valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("The LLM response must be a JSON object.")
    return data

def _request_character_sections(
    client: OpenAI,
    model: str,
    answers: Dict[str, str],
) -> Dict[str, Any]:
    """Call an OpenAI-compatible endpoint with JSON-mode fallback."""
    user_payload = {
        "character_answers": {
            FIELD_LABELS.get(key, key.replace("_", " ")): value
            for key, value in answers.items()
        }
    }
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
            + "\n\nIMPORTANT: Respond with one valid JSON object only. No Markdown or explanation.",
        },
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False),
        },
    ]

    base_kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0.35,
        # Reasoning models may use part of the completion budget internally.
        "max_tokens": 1600,
    }
    if model.startswith("openai/gpt-oss"):
        base_kwargs["reasoning_effort"] = "low"

    try:
        response = client.chat.completions.create(
            **base_kwargs,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        message = str(exc).lower()
        json_mode_problem = any(
            term in message
            for term in (
                "response_format",
                "json_object",
                "json mode",
                "not supported",
                "unsupported parameter",
                "json_validate_failed",
                "failed to validate json",
            )
        )
        if not json_mode_problem:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        # Retry without response_format; the system prompt still requires JSON.
        response = client.chat.completions.create(**base_kwargs)

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The LLM returned an empty response.")
    return _parse_json_object(content)

def _validate_prompt_sections(data: Dict[str, Any]) -> Dict[str, str]:
    """Validate and normalize the fields returned by the LLM."""
    required = [
        "subject", "appearance", "wardrobe", "pose", "art_direction", "background"
    ]
    cleaned = {}

    for key in required:
        value = data.get(key, "")
        if not isinstance(value, str):
            value = str(value) if value is not None else ""
        cleaned[key] = " ".join(value.split()).strip()

    if not cleaned["subject"]:
        raise ValueError("The LLM did not return the required 'subject' field.")

    cleaned["character_summary"] = str(data.get("character_summary", "")).strip()
    cleaned["negative_prompt"] = str(data.get("negative_prompt", "")).strip()
    if not cleaned["negative_prompt"]:
        cleaned["negative_prompt"] = DEFAULT_NEGATIVE_PROMPT

    return cleaned

def build_character_prompt(
    raw_answers: Dict[str, Any],
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a structured prompt package from questionnaire answers."""
    answers = normalize_character_answers(raw_answers)

    if client is None:
        client, configured_model = create_llm_client()
        model = model or configured_model
    elif model is None:
        model = DEFAULT_LLM_MODEL

    llm_sections = _request_character_sections(client, model, answers)
    sections = _validate_prompt_sections(llm_sections)

    framing = answers.get("framing", "full body")
    positive_prompt = CHARACTER_PROMPT_TEMPLATE.format(
        subject=sections["subject"],
        appearance=sections["appearance"],
        wardrobe=sections["wardrobe"],
        pose=sections["pose"],
        art_direction=sections["art_direction"],
        background=sections["background"],
        framing=framing,
    )

    return {
        "character_summary": sections["character_summary"],
        "positive_prompt": " ".join(positive_prompt.split()),
        "negative_prompt": sections["negative_prompt"],
        "sections": sections,
        "source_answers": answers,
        "llm_model": model,
    }


