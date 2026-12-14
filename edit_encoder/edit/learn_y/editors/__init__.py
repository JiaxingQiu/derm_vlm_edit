"""Learn Y editors. The notebook switches ``get_editor(name)``."""

from __future__ import annotations

import re


def available() -> list[str]:
    return ["linear", "last_block", "lora8", "lora16", "..."]


def get_editor(name: str):
    key = name.lower().strip()
    if key == "linear":
        from edit_encoder.edit.learn_y.editors.linear import LinearEditor

        return LinearEditor()
    if key == "last_block":
        from edit_encoder.edit.learn_y.editors.last_block import LastBlockEditor

        return LastBlockEditor()
    match = re.fullmatch(r"lora(\d+)", key)
    if match:
        from edit_encoder.edit.learn_y.editors.lora import LoraEditor

        return LoraEditor(int(match.group(1)))
    raise ValueError(
        f"Unknown learn_y editor {name!r}. Available: linear, last_block, lora8, lora16, ..."
    )
