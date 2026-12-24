# Custom Character Creator

A Streamlit application that turns a character questionnaire into an LLM-structured prompt and generates a character image with Stable Diffusion.

## Sample images

<!-- Replace docs/images/sample-1.png and sample-2.png with your own images (keep the names). -->

| Sample 1 | Sample 2 |
| :---: | :---: |
| <img src="docs/images/sample-1.png" alt="Sample character 1" width="320"> | <img src="docs/images/sample-2.png" alt="Sample character 2" width="320"> |

## Pipeline

1. Collect character details using dropdown suggestions or custom text.
2. Normalize the answers into a Python dictionary.
3. Send the answers to an OpenAI-compatible LLM endpoint (Groq by default).
4. Validate the structured response and assemble positive/negative prompts.
5. Generate an image using the DreamShaper 8 Stable Diffusion 1.5 checkpoint.

## Project structure

```text
custom-character-creator/
├── app.py
├── character_creator/
│   ├── __init__.py
│   ├── character_questions.py
│   ├── config.py
│   ├── image_generator.py
│   └── prompt_engine.py
├── docs/
│   └── images/
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.12 recommended (the pinned packages do not install on 3.11 or older).
- NVIDIA GPU recommended for practical image-generation speed.
- A Groq API key or another OpenAI-compatible Chat Completions provider.
- Several GB of free disk space for the model cache.

## Installation (Windows PowerShell)

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install a PyTorch build compatible with your CUDA setup using the official selector:
https://pytorch.org/get-started/locally/

Then install the remaining project dependencies:

```powershell
pip install -r requirements.txt
```

## Configure the LLM

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your actual API key:

```env
LLM_API_KEY=your_real_groq_api_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
```

Never commit `.env` or publish your API key.

## Run the application

From the project root:

```powershell
python -m streamlit run app.py
```

The first image-model load downloads the checkpoint and may take several minutes. Later runs use the local Hugging Face cache.

## Notes

- DreamShaper 8 is a Stable Diffusion 1.5 fine-tune.
- The application caches the pipeline with `st.cache_resource` so Streamlit reruns do not repeatedly load model weights.
- Low-VRAM mode enables available memory optimizations, including attention slicing and model CPU offload. VAE slicing is enabled only when supported by the installed Diffusers version.
- CPU inference is supported by Diffusers but is very slow.
- Review the model card/license and the LLM provider's terms before public or commercial use.
