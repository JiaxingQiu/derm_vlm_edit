"""VLM client wrappers — GPT-5.4, Claude Opus 4.8, GPT-5.3 via Azure.

Each query function accepts an optional ``examples`` list of (Image, "YES"/"NO")
pairs for few-shot prompting.
"""

from __future__ import annotations

import base64
import importlib.util
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

_REPO = Path(__file__).resolve().parents[4]
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

def _tokens():
    """Repo-root ``tokens.py``, shared by every folder that calls a model API."""
    path = _REPO / "tokens.py"
    spec = importlib.util.spec_from_file_location("dermedit_tokens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _image_b64(image: Image.Image, max_side: int = 2048, quality: int = 90) -> str:
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _data_url(image: Image.Image) -> str:
    return f"data:image/jpeg;base64,{_image_b64(image)}"


# ---------------------------------------------------------------------------
# GPT (OpenAI) few-shot content builder
# ---------------------------------------------------------------------------

def _gpt_content(image: Image.Image, prompt: str, examples: list[tuple[Image.Image, str]] | None = None) -> list:
    parts = []
    if examples:
        for ex_img, ex_label in examples:
            parts.append({"type": "text", "text": f"Example ({ex_label}):"})
            parts.append({"type": "image_url", "image_url": {"url": _data_url(ex_img), "detail": "high"}})
    parts.append({"type": "text", "text": "Now label this image:"})
    parts.append({"type": "image_url", "image_url": {"url": _data_url(image), "detail": "high"}})
    parts.append({"type": "text", "text": prompt})
    return parts


# ---------------------------------------------------------------------------
# Claude (Anthropic) few-shot content builder
# ---------------------------------------------------------------------------

def _claude_content(image: Image.Image, prompt: str, examples: list[tuple[Image.Image, str]] | None = None) -> list:
    parts = []
    if examples:
        for ex_img, ex_label in examples:
            parts.append({"type": "text", "text": f"Example ({ex_label}):"})
            parts.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": _image_b64(ex_img)},
            })
    parts.append({"type": "text", "text": "Now label this image:"})
    parts.append({
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": _image_b64(image)},
    })
    parts.append({"type": "text", "text": prompt})
    return parts


# ---------------------------------------------------------------------------
# GPT-5.4
# ---------------------------------------------------------------------------

def gpt54_client():
    from openai import AzureOpenAI

    tokens = _tokens()
    return AzureOpenAI(
        api_version="2024-12-01-preview",
        azure_endpoint=tokens.AZURE_GPT54_ENDPOINT,
        api_key=tokens.AZURE_GPT54_API_KEY,
    )


def gpt54_query(
    client, image: Image.Image, system: str, prompt: str,
    max_tokens: int = 256, examples: list[tuple[Image.Image, str]] | None = None,
) -> str:
    resp = client.chat.completions.create(
        model=_tokens().AZURE_GPT54_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": _gpt_content(image, prompt, examples)},
        ],
        max_completion_tokens=max_tokens,
    )
    return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# Claude Opus 4.8
# ---------------------------------------------------------------------------

def opus48_client():
    from anthropic import AnthropicFoundry

    tokens = _tokens()
    return AnthropicFoundry(
        api_key=tokens.AZURE_ANTHROPIC_API_KEY,
        base_url=tokens.AZURE_ANTHROPIC_ENDPOINT,
    )


def opus48_query(
    client, image: Image.Image, system: str, prompt: str,
    max_tokens: int = 256, examples: list[tuple[Image.Image, str]] | None = None,
) -> str:
    msg = client.messages.create(
        model=_tokens().AZURE_CLAUDE_OPUS48_DEPLOYMENT,
        system=system,
        messages=[
            {"role": "user", "content": _claude_content(image, prompt, examples)},
        ],
        max_tokens=max_tokens,
    )
    return msg.content[0].text


# ---------------------------------------------------------------------------
# GPT-5.3 (cheaper backup / third vote)
# ---------------------------------------------------------------------------

def gpt53_client():
    from openai import AzureOpenAI

    return AzureOpenAI(
        api_version="2024-12-01-preview",
        azure_endpoint="https://sa-qd-mlsj68kc-eastus2.cognitiveservices.azure.com/",
        api_key=_tokens().AZURE_GPT53_API_KEY,
    )


def gpt53_query(
    client, image: Image.Image, system: str, prompt: str,
    max_tokens: int = 256, examples: list[tuple[Image.Image, str]] | None = None,
) -> str:
    resp = client.chat.completions.create(
        model="gpt-5.3-chat",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": _gpt_content(image, prompt, examples)},
        ],
        max_completion_tokens=max_tokens,
    )
    return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODELS = {
    "gpt54": (gpt54_client, gpt54_query),
    "opus48": (opus48_client, opus48_query),
    "gpt53": (gpt53_client, gpt53_query),
}
