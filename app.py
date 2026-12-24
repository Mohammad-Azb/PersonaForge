"""Streamlit frontend for the Custom Character Creator."""
from io import BytesIO

import streamlit as st

from character_creator.character_questions import QUESTION_SECTIONS, FIELD_LABELS, normalize_character_answers
from character_creator.config import (
    DEFAULT_GUIDANCE,
    DEFAULT_HEIGHT,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
)
from character_creator.image_generator import load_image_pipeline, generate_character_image
from character_creator.prompt_engine import build_character_prompt

st.set_page_config(
    page_title="Custom Character Creator",
    page_icon="🎨",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading Stable Diffusion model...")
def get_pipeline():
    """Cache the model so Streamlit reruns do not reload several GB of weights."""
    return load_image_pipeline()

def add_questionnaire_field(field_key: str, options: list[str]) -> str:
    """Render a dropdown with an explicit custom-value option."""
    label = FIELD_LABELS[field_key]
    custom_option = "Enter a custom value..."
    selected = st.selectbox(
        label,
        options=[""] + options + [custom_option],
        index=0,
        key=f"select_{field_key}",
        format_func=lambda option: option or "No preference",
    )

    if selected == custom_option:
        return st.text_input(
            f"Custom {label.lower()}",
            key=f"custom_{field_key}",
            placeholder=f"Type {label.lower()}...",
        ).strip()
    return selected.strip()

st.title("🎨 Custom Character Creator")
st.caption("Design a character with a guided questionnaire, then generate it with AI.")

with st.sidebar:
    st.header("Generation settings")
    width = st.select_slider(
        "Image width",
        options=[512, 576, 640, 704, 768],
        value=DEFAULT_WIDTH if DEFAULT_WIDTH in [512, 576, 640, 704, 768] else 512,
    )
    height = st.select_slider(
        "Image height",
        options=[512, 576, 640, 704, 768],
        value=DEFAULT_HEIGHT if DEFAULT_HEIGHT in [512, 576, 640, 704, 768] else 768,
    )
    steps = st.slider("Inference steps", 10, 50, DEFAULT_STEPS, 1)
    guidance = st.slider("Guidance scale", 1.0, 12.0, float(DEFAULT_GUIDANCE), 0.5)
    seed = st.number_input("Seed", min_value=0, max_value=2_147_483_647, value=DEFAULT_SEED, step=1)
    st.caption("Higher resolution and more steps generally increase generation time and VRAM use.")

# No st.form here: the page must rerun on each choice so that
# the custom text box appears as soon as it is selected.
st.subheader("Character details")
st.caption("Fill in as much or as little as you like.")
answers = {}

tabs = st.tabs(list(QUESTION_SECTIONS))
for tab, fields in zip(tabs, QUESTION_SECTIONS.values()):
    with tab:
        columns = st.columns(2)
        for index, (field_key, options) in enumerate(fields.items()):
            with columns[index % 2]:
                answers[field_key] = add_questionnaire_field(field_key, options)

answers["additional_details"] = st.text_area(
    "Additional custom details",
    placeholder=(
        "Anything else? For example: personality cues, cultural clothing details, "
        "a specific hairstyle, or details not listed above."
    ),
    height=110,
).strip()

submitted = st.button(
    "✨ Generate character",
    type="primary",
    width="stretch",
)

if submitted:
    try:
        clean_answers = normalize_character_answers(answers)

        with st.spinner("Creating your character prompt..."):
            prompt_package = build_character_prompt(clean_answers)

        with st.spinner("Loading the image model and generating your character..."):
            pipeline = get_pipeline()
            result = generate_character_image(
                pipeline=pipeline,
                prompt_package=prompt_package,
                seed=int(seed),
                steps=int(steps),
                guidance=float(guidance),
                width=int(width),
                height=int(height),
            )

        st.session_state["character_result"] = result
        st.session_state["prompt_package"] = prompt_package

    except Exception as exc:
        st.error(f"Generation failed: {exc}")

result = st.session_state.get("character_result")
prompt_package = st.session_state.get("prompt_package")

if result:
    st.divider()
    st.subheader("Your generated character")

    left, right = st.columns([1.15, 1])
    with left:
        st.image(result["image"], width="stretch")
        image_bytes = BytesIO()
        result["image"].save(image_bytes, format="PNG")
        st.download_button(
            "⬇️ Download PNG",
            data=image_bytes.getvalue(),
            file_name=f"character_seed_{result['seed']}.png",
            mime="image/png",
            width="stretch",
        )

    with right:
        if result.get("nsfw_content_detected"):
            st.warning("The safety filter blocked this image. Change the details or seed and try again.")
        st.markdown("#### Character summary")
        st.write(prompt_package.get("character_summary") or "No summary returned.")
        st.markdown("#### Generation details")
        st.write(
            {
                "Seed": result["seed"],
                "Resolution": f'{result["width"]} × {result["height"]}',
                "Steps": result["steps"],
                "Guidance": result["guidance"],
                "Generation time": f'{result["elapsed_seconds"]:.1f} seconds',
            }
        )
        if result["positive_prompt_truncated"] or result["negative_prompt_truncated"]:
            st.warning("One or both prompts were truncated to fit the model's text encoder.")

    with st.expander("View generated prompts"):
        st.markdown("**Positive prompt**")
        st.write(result["positive_prompt"])
        st.markdown("**Negative prompt**")
        st.write(result["negative_prompt"])
        st.markdown("**Structured LLM sections**")
        st.json(prompt_package.get("sections", {}))
