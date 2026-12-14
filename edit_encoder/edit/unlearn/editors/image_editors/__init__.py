"""Image-intervention editors. The notebook switches ``image_editors_<mode>``."""

from __future__ import annotations

import importlib

MODES = (
    "center",
    "yolo_lesion",
    "vlm_crop",
    "panderm_seg",
    "sam",
    "skinsam",
    "cgmedsam",
    "malvil",
)


def available() -> list[str]:
    return [f"image_editors_{mode}" for mode in MODES]


def get_image_editor(name: str):
    key = name.lower().strip().replace("-", "_")
    if key.startswith("image_editors_"):
        key = key[len("image_editors_"):]
    if key not in MODES:
        known = ", ".join(available())
        raise ValueError(f"Unknown image editor {name!r}. Available: {known}")
    module_name = f"edit_encoder.edit.unlearn.editors.image_editors.{key}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(f"image_editors_{key} is registered but {module_name} is not implemented") from exc
    editor = getattr(module, "Editor", None)
    if editor is None:
        raise ValueError(f"{module_name} must define class Editor")
    return editor()
