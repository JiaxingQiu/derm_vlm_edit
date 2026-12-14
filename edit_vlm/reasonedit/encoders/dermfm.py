"""DermFM-Zero-Open image encoder.

Dermatology vision–language model from the PanDerm group (2026). The vision
tower is PanDerm ViT-L/16. The published linear-probe embedding is the
1024-d mean of the patch tokens, before the image projection. The 768-d
``features="aligned"`` vector is the zero-shot projection of that same pool.

Weights are gated on Hugging Face (``redlessone/DermFM-Zero``). The checkpoint
does not load in upstream ``open_clip``; the first call clones the official
fork into ``encoders/.cache/DermFM-Zero`` and imports it under a private
module name so the installed ``open_clip`` package stays in place.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Union

import torch
from PIL import Image

from .base import ImageEncoder

_FORK_URL = "https://github.com/SiyuanYan1/DermFM-Zero.git"
_FORK_DIR = Path(__file__).resolve().parent / ".cache" / "DermFM-Zero"
_MODEL_ID = "hf-hub:redlessone/DermFM-Zero"
_PACKAGE = "dermfm_open_clip"


def _fork_ready(root: Path) -> bool:
    src = root / "src"
    return (
        (src / "open_clip" / "factory.py").is_file()
        and (src / "CAE" / "models" / "modeling_finetune.py").is_file()
        and (src / "CAE" / "furnace" / "utils.py").is_file()
    )


def _ensure_fork() -> Path:
    if _fork_ready(_FORK_DIR):
        return _FORK_DIR / "src"
    if _FORK_DIR.exists():
        shutil.rmtree(_FORK_DIR)
    _FORK_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DermFMEncoder] cloning {_FORK_URL}")
    subprocess.run(
        [
            "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            _FORK_URL, str(_FORK_DIR),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "sparse-checkout", "set", "src/open_clip", "src/CAE"],
        cwd=_FORK_DIR,
        check=True,
    )
    if not _fork_ready(_FORK_DIR):
        raise RuntimeError(f"DermFM-Zero checkout is incomplete: {_FORK_DIR}")
    return _FORK_DIR / "src"


def _ensure_pkg_resources():
    """The vendored CAE CLIP file does ``from pkg_resources import packaging``.

    ``pkg_resources`` ships with setuptools, which this environment does not
    have. The only use is ``packaging.version.parse`` on the torch version.
    """
    if "pkg_resources" in sys.modules:
        return
    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        import types

        import packaging.version

        module = types.ModuleType("pkg_resources")
        module.packaging = types.SimpleNamespace(version=packaging.version)
        sys.modules["pkg_resources"] = module


def _load_fork():
    """Import the DermFM OpenCLIP fork without replacing the installed package."""
    _ensure_pkg_resources()
    loaded = sys.modules.get(_PACKAGE)
    if loaded is not None:
        return loaded
    src = _ensure_fork()
    src_text = str(src)
    if src_text not in sys.path:
        sys.path.append(src_text)
    init = src / "open_clip" / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        _PACKAGE,
        init,
        submodule_search_locations=[str(src / "open_clip")],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import the DermFM OpenCLIP fork from {init}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE] = module
    spec.loader.exec_module(module)
    return module


def _gated(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = ("401", "403", "gated", "unauthorized", "access to model", "cannot access")
    return any(marker in text for marker in markers)


class DermFMEncoder(ImageEncoder):
    """DermFM-Zero-Open. ``features="prehead"`` is the 1024-d linear-probe vector."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cpu",
        pool: str = "cls",
        features: str = "prehead",
    ):
        if pool not in ("cls", "mean"):
            raise ValueError(f"pool must be cls or mean, got {pool!r}")
        if features not in ("prehead", "aligned"):
            raise ValueError(f"features must be prehead or aligned, got {features!r}")
        # The released tower mean-pools patch tokens. ``pool`` is accepted so
        # the unlearn and learn_y loaders can pass ``pool="cls"``.
        self._pool = pool
        self._features = features
        self._device = torch.device(device) if isinstance(device, str) else device
        self._model = None
        self._preprocess = None

    def _load(self):
        if self._model is not None:
            return
        print(f"[DermFMEncoder] Loading {_MODEL_ID} ({self._features}) ...")
        try:
            fork = _load_fork()
            model, _train, preprocess = fork.create_model_and_transforms(
                _MODEL_ID,
                device=self._device,
                linear_prob=self._features == "prehead",
            )
        except Exception as exc:
            if _gated(exc):
                raise RuntimeError(
                    "DermFM-Zero weights are gated. Accept the terms at "
                    "https://huggingface.co/redlessone/DermFM-Zero and run "
                    "huggingface-cli login, then retry."
                ) from exc
            raise
        model.eval()
        text = getattr(model, "text", None)
        if text is not None and self._device.type == "cuda":
            text.to("cpu")
        trunk = model.visual.trunk
        if model.visual.use_prehead_features:
            dim = int(trunk.embed_dim)
        else:
            dim = int(trunk.head.out_features)
        self._model = model
        self._preprocess = preprocess
        self._dim = dim
        print(f"[DermFMEncoder] Loaded ({self._dim}-d, features={self._features})")

    def _pixels(self, images: List[Image.Image]) -> torch.Tensor:
        images = [image.convert("RGB") if image.mode != "RGB" else image for image in images]
        return torch.stack([self._preprocess(image) for image in images]).to(self._device)

    def _embed(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        self._load()
        pixels = self._pixels(self._ensure_list(images))
        return self._model.encode_image(pixels).float()

    @torch.no_grad()
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        return self._embed(images)

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    @property
    def name(self) -> str:
        if self._features == "aligned":
            return "dermfm_aligned"
        return "dermfm"
