"""Standalone encoders for dual-embedding codebook keys.

    from edit_vlm.reasonedit.encoders import get_image_encoder, get_text_encoder

    image_enc = get_image_encoder("dinov2", device="cuda:0", pool="cls")
    text_enc = get_text_encoder("sbert", device="cuda:0")
"""

from __future__ import annotations

import inspect

from .base import ImageEncoder
from .images import ENCODE_SHORT_EDGE, downsize_pil, load_rgb
from .biomedclip import BiomedCLIPEncoder
from .dermfm import DermFMEncoder
from .dermatollama import DermatoLlamaEncoder
from .dinov2 import DINOv2Encoder
from .medgemma import MedGemmaEncoder
from .monet import MONETEncoder
from .panderm import PanDermEncoder
from .text import SentenceEncoder

# short name -> (class, default kwargs)
_IMAGE = {
    "dinov2": (DINOv2Encoder, {}),
    "dinov2-small": (DINOv2Encoder, {"model_name": "facebook/dinov2-small"}),
    "dinov2-base": (DINOv2Encoder, {"model_name": "facebook/dinov2-base"}),
    "dinov2-large": (DINOv2Encoder, {"model_name": "facebook/dinov2-large"}),
    "dinov2-giant": (DINOv2Encoder, {"model_name": "facebook/dinov2-giant"}),
    "biomedclip": (BiomedCLIPEncoder, {}),
    "panderm": (PanDermEncoder, {}),
    "monet": (MONETEncoder, {}),
    "dermfm": (DermFMEncoder, {}),
    "dermfm-aligned": (DermFMEncoder, {"features": "aligned"}),
    "dermatollama-mean_pool": (DermatoLlamaEncoder, {"pool": "mean_pool"}),
    "dermatollama-last_token": (DermatoLlamaEncoder, {"pool": "last_token"}),
    "medgemma-mean_pool": (MedGemmaEncoder, {"pool": "mean_pool"}),
    "medgemma-last_token": (MedGemmaEncoder, {"pool": "last_token"}),
}

_TEXT = {
    "sbert": (SentenceEncoder, {
        "model_name": "sentence-transformers/paraphrase-mpnet-base-v2",
        "short_name": "sbert",
    }),
    "minilm": (SentenceEncoder, {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "short_name": "minilm",
    }),
}


def _construct(cls, defaults: dict, device, kwargs: dict):
    """Build ``cls``, forwarding only parameters its constructor accepts."""
    raw = {**defaults, "device": device, **kwargs}
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return cls(**raw)
    accepted = set(params) - {"self"}
    dropped = sorted(k for k in raw if k not in accepted)
    if dropped:
        print(f"[encoders] {cls.__name__} ignores {dropped}")
    return cls(**{k: v for k, v in raw.items() if k in accepted})


def _lookup(registry: dict, name: str, kind: str):
    key = name.lower().strip()
    if key not in registry:
        raise ValueError(
            f"Unknown {kind} encoder {name!r}. Available: {sorted(registry)}"
        )
    return registry[key]


_UNPREDEMB_BASES = ("dinov2", "panderm", "biomedclip", "monet", "dermfm")
_UNPREDEMB_OBJECTIVES = ("jepa", "dino", "byol")


def _unpredemb_names() -> list[str]:
    return [
        f"unpredemb-{base}-{objective}"
        for base in _UNPREDEMB_BASES
        for objective in _UNPREDEMB_OBJECTIVES
    ]


def _unpredemb_spec(name: str):
    """``unpredemb-dinov2-byol`` -> base and objective. None when it is not one."""
    key = name.lower().strip()
    if not key.startswith("unpredemb-"):
        return None
    body = key[len("unpredemb-"):]
    for objective in _UNPREDEMB_OBJECTIVES:
        suffix = f"-{objective}"
        if body.endswith(suffix):
            base = body[: -len(suffix)]
            if base in _UNPREDEMB_BASES:
                return {"base": base, "objective": objective}
    raise ValueError(
        f"Unknown image encoder {name!r}. Available: {sorted(_IMAGE) + _unpredemb_names()}"
    )


import re as _re

_LEARNY_FIXED = ("last_block", "linear")
_LEARNY_BASES = _UNPREDEMB_BASES + ("dermfm-aligned",)
_LEARNY_LORA_RE = _re.compile(r"lora\d+")


_TOPK_RE = _re.compile(r"-top(\d+)dx$")
_LEARNY_LOSSES = ("infonce", "supcon")


def _learny_spec(name: str):
    """``learny-panderm-last_block-infonce-top3dx-y16``. The grain is ``y16``, ``y_mid``, or ``y3``."""
    key = name.lower().strip()
    if not key.startswith("learny-"):
        return None
    body = key[len("learny-"):]
    label_col = None
    for suffix, grain in (("-y_mid", "y_mid"), ("-y16", "y16"), ("-y3", "y3")):
        if body.endswith(suffix):
            label_col = grain
            body = body[: -len(suffix)]
            break
    if label_col is None:
        return None
    aug = None
    aug_at = body.rfind("-aug_")
    if aug_at != -1:
        aug = body[aug_at + len("-aug_"):]
        body = body[:aug_at]
    # strip optional -topNdx suffix
    top_k = None
    tm = _TOPK_RE.search(body)
    if tm:
        top_k = int(tm.group(1))
        body = body[: tm.start()]
    # strip optional -loss suffix
    loss = None
    for l in _LEARNY_LOSSES:
        if body.endswith(f"-{l}"):
            loss = l
            body = body[: -len(l) - 1]
            break
    # match method
    def _build(base, method):
        spec = {"base": base, "objective": method}
        if top_k is not None:
            spec["top_k"] = top_k
        if loss is not None:
            spec["loss"] = loss
        if aug:
            spec["aug"] = aug
        if label_col is not None:
            spec["label_col"] = label_col
        return spec

    for method in _LEARNY_FIXED:
        suffix = f"-{method}"
        if body.endswith(suffix):
            base = body[: -len(suffix)]
            if base in _LEARNY_BASES:
                return _build(base, method)
    m = _re.search(r"-(lora\d+)$", body)
    if m:
        base = body[: m.start()]
        if base in _LEARNY_BASES:
            return _build(base, m.group(1))
    return None


def get_image_encoder(name: str, device="cpu", **kwargs) -> ImageEncoder:
    """Create an image encoder by short name. Unknown kwargs are ignored."""
    learny = _learny_spec(name)
    if learny is not None:
        from edit_encoder.edit.learn_y.encoder import LearnYEncoder
        return _construct(LearnYEncoder, learny, device, kwargs)
    spec = _unpredemb_spec(name)
    if spec is not None:
        from edit_encoder.edit.unlearn.encoder import UnpredEmbEncoder
        return _construct(UnpredEmbEncoder, spec, device, kwargs)
    try:
        cls, defaults = _lookup(_IMAGE, name, "image")
    except ValueError:
        known = sorted(_IMAGE) + _unpredemb_names()
        raise ValueError(f"Unknown image encoder {name!r}. Available: {known}") from None
    return _construct(cls, defaults, device, kwargs)


def get_text_encoder(name: str, device="cpu", **kwargs) -> SentenceEncoder:
    """Create a text encoder by short name. Unknown kwargs are ignored."""
    cls, defaults = _lookup(_TEXT, name, "text")
    return _construct(cls, defaults, device, kwargs)


def encoder_tag(name: str, kind: str = "image", **kwargs) -> str:
    """Resolved tag used in the balancing-weight key. Does not load weights."""
    if kind == "text":
        return get_text_encoder(name, device="cpu", **kwargs).name
    return get_image_encoder(name, device="cpu", **kwargs).name


__all__ = [
    "ENCODE_SHORT_EDGE",
    "downsize_pil",
    "load_rgb",
    "ImageEncoder",
    "DINOv2Encoder",
    "BiomedCLIPEncoder",
    "PanDermEncoder",
    "MONETEncoder",
    "DermFMEncoder",
    "DermatoLlamaEncoder",
    "MedGemmaEncoder",
    "SentenceEncoder",
    "get_image_encoder",
    "get_text_encoder",
    "encoder_tag",
]
