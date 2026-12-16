"""LLM soft normalization: decide if a free-text correction matches a y16 category.

Uses the Azure GPT-5.4 deployment in the repo-root ``tokens.py``.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from openai import AzureOpenAI

_TOKENS = Path(__file__).resolve().parents[2] / "tokens.py"

AZURE_API_VERSION = "2024-12-01-preview"

SYSTEM = (
    "You are a board-certified dermatologist and dermatopathologist. "
    "You will be given a clinician's free-text diagnosis and a pathology-confirmed "
    "diagnostic category from a 16-class taxonomy. Decide whether the free-text "
    "diagnosis is a clinically reasonable description of the pathology category — "
    "i.e. the same disease or a recognized clinical synonym/subtype that falls "
    "under that category.\n\n"
    "Respond with a JSON object: {\"match\": true/false, \"reason\": \"<one sentence>\"}."
)

PROMPT = (
    "Free-text diagnosis: \"{human_raw}\"\n"
    "Pathology category: \"{gt_y16}\"\n\n"
    "Does the free-text diagnosis clinically match this pathology category?"
)

_CLIENT: tuple[AzureOpenAI, str] | None = None


def _gpt54():
    spec = importlib.util.spec_from_file_location("dermedit_gpt54_tokens", _TOKENS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _client() -> tuple[AzureOpenAI, str]:
    global _CLIENT
    if _CLIENT is None:
        tokens = _gpt54()
        _CLIENT = (
            AzureOpenAI(
                api_key=tokens.AZURE_GPT54_API_KEY,
                api_version=AZURE_API_VERSION,
                azure_endpoint=tokens.AZURE_GPT54_ENDPOINT,
            ),
            tokens.AZURE_GPT54_DEPLOYMENT,
        )
    return _CLIENT


def _parse(text: str) -> dict:
    raw = (text or "").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
    return {
        "match": bool(data.get("match", False)),
        "reason": str(data.get("reason", "")),
    }


def judge(human_raw: str, gt_y16: str) -> dict:
    """Return {"match": bool, "reason": str}."""
    client, deployment = _client()
    resp = client.chat.completions.create(
        model=deployment,
        max_completion_tokens=512,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT.format(human_raw=human_raw, gt_y16=gt_y16)},
        ],
    )
    return _parse(resp.choices[0].message.content)
