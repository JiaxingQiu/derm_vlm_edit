"""Learn Reason editors. None are implemented yet."""

from __future__ import annotations


def available() -> list[str]:
    return []


def get_editor(name: str):
    raise NotImplementedError(
        f"learn_reason has no editor named {name!r}. "
        "Add one under edit_encoder/learn_reason/editors/<name>/ "
        "with fit() and apply(), and register it in get_editor."
    )
