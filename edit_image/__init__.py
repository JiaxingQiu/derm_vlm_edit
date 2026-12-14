"""Counterfactual editors for one dermoscopy image.

``Editor("manual")`` draws spurious artifacts by hand. A later editor is a
sibling module with the same ``apply`` and is selected by name:

    Editor("manual").apply(image, "hair", density="overlay")
    Editor("dermaflux").apply(image, "hair", density="overlay")

``compose`` draws one image from the product of those artifacts. Each artifact
is an independent gate; augment is on by default.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

_NAMES = ("manual",)

_COMPOSE_ORDER = (
    "black_background",
    "temperature",
    "dscope_border",
    "hair",
    "purple_ink",
    "ruler",
    "crop",
    "augment",
)


def stable_seed(*parts) -> int:
    """Deterministic seed from hashable parts (user, model, uid, …)."""
    text = "|".join(str(p) for p in parts)
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


@dataclass(frozen=True)
class ComposeConfig:
    """Gates and parameter laws for one composed counterfactual.

    A gate of 1 always applies the artifact. A gate of 0 leaves the image
    unchanged at that step. Composition follows ``_COMPOSE_ORDER``.
    """

    p_black_background: float = 0.5
    p_temperature: float = 0.5
    temperature_low: float = -0.5
    temperature_high: float = 0.5
    p_dscope_border: float = 0.5
    p_hair: float = 0.5
    hair_densities: tuple = ("peripheral", "overlay")
    p_purple_ink: float = 0.5
    p_ruler: float = 0.5
    p_crop: float = 0.0
    crop_spans: tuple = (2, 3)
    p_augment: float = 1.0
    augment_strength: str = "mild"
    augment_size: int | None = None


# Named presets ---------------------------------------------------------

ComposeConfig.EVAL = ComposeConfig()

ComposeConfig.EVAL_STRONG = ComposeConfig(
    p_black_background=0, p_temperature=0, p_dscope_border=0,
    p_hair=0, p_purple_ink=0, p_ruler=0, p_crop=0,
    p_augment=1, augment_strength="strong", augment_size=224,
)

ComposeConfig.TRAINING = ComposeConfig(
    p_black_background=0, p_dscope_border=0, p_ruler=0,
    p_temperature=1.0, temperature_low=-0.5, temperature_high=0.5,
    p_hair=0.4, hair_densities=("peripheral", "overlay"),
    p_purple_ink=0.3,
    p_crop=0.7, crop_spans=(2, 3),
    p_augment=0, augment_strength="mild",
)

ComposeConfig.MILD = ComposeConfig(
    p_black_background=0, p_temperature=0, p_dscope_border=0,
    p_hair=0, p_purple_ink=0, p_ruler=0, p_crop=0,
    p_augment=1, augment_strength="mild",
)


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

    def compose(self, image, seed: int | None = None, config: ComposeConfig | None = None):
        """One draw from the product of independent artifact gates.

        Returns ``(image, draw)``. ``draw`` records the seed and, for each
        artifact, the parameters that fired or ``None`` when the gate was off.
        The same seed returns the same image and the same draw.
        """
        config = config or ComposeConfig()
        master = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(np.random.SeedSequence([master & 0xFFFFFFFF, master >> 32]))
        draw = {"seed": master}
        out = image
        for name in _COMPOSE_ORDER:
            gate = _gate(config, name)
            if float(rng.random()) >= gate:
                draw[name] = None
                continue
            params = _params(config, name, rng)
            child = int(rng.integers(0, 2**31 - 1))
            out = self.apply(out, name, seed=child, **params)
            draw[name] = params or True
        if out is image:
            from PIL import Image

            if isinstance(image, Image.Image):
                out = image.convert("RGB") if image.mode != "RGB" else image.copy()
            else:
                with Image.open(image) as opened:
                    out = opened.convert("RGB")
        return out, draw


def available() -> tuple[str, ...]:
    return _NAMES


def _apply(name: str):
    if name == "manual":
        from edit_image.edit.manual import apply

        return apply
    known = ", ".join(_NAMES)
    raise ValueError(f"Unknown image editor {name!r}. Available: {known}")


def _gate(config: ComposeConfig, name: str) -> float:
    return {
        "black_background": config.p_black_background,
        "temperature": config.p_temperature,
        "dscope_border": config.p_dscope_border,
        "hair": config.p_hair,
        "purple_ink": config.p_purple_ink,
        "ruler": config.p_ruler,
        "crop": config.p_crop,
        "augment": config.p_augment,
    }[name]


def _params(config: ComposeConfig, name: str, rng: np.random.Generator) -> dict:
    if name == "temperature":
        low, high = config.temperature_low, config.temperature_high
        return {"delta": float(rng.uniform(low, high))}
    if name == "hair":
        densities = tuple(config.hair_densities)
        if not densities:
            raise ValueError("hair_densities is empty")
        return {"density": str(rng.choice(densities))}
    if name == "crop":
        spans = tuple(config.crop_spans)
        return {"span": int(rng.choice(spans))}
    if name == "augment":
        params = {"strength": str(config.augment_strength)}
        if config.augment_size is not None:
            params["size"] = int(config.augment_size)
        return params
    return {}
