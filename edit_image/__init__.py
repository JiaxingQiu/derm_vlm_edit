"""Counterfactual editors for one dermoscopy image.

``Editor("manual")`` draws spurious artifacts by hand. A later editor is a
sibling module with the same ``apply`` and is selected by name:

    Editor("manual").apply(image, "hair", density="overlay")
    Editor("dermaflux").apply(image, "hair", density="overlay")
"""

from __future__ import annotations

_NAMES = ("manual",)


class Editor:
    """One named editor. ``apply`` changes a single artifact and returns a new image."""

    def __init__(self, name: str = "manual", seed: int = 0):
        key = (name or "manual").strip().lower().replace("-", "_")
        if key not in _NAMES:
            known = ", ".join(_NAMES)
            raise ValueError(f"Unknown image editor {name!r}. Available: {known}")
        self.name = key
        self.seed = int(seed)

    def apply(self, image, artifact: str, **params):
        """Add ``artifact``. ``seed`` in ``params`` overrides the editor seed."""
        seed = params.pop("seed", self.seed)
        return _apply(self.name)(image, artifact, seed=seed, **params)


def available() -> tuple[str, ...]:
    return _NAMES


def _apply(name: str):
    if name == "manual":
        from edit_image.manual import apply

        return apply
    known = ", ".join(_NAMES)
    raise ValueError(f"Unknown image editor {name!r}. Available: {known}")
