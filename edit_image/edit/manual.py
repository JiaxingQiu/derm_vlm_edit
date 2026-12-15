"""Hand-drawn spurious artifacts on a dermoscopy image.

Each artifact is added. Nothing is removed. The same image and seed draw the
same edit. Body position is not here: it is anatomy, not an imaging artifact.

    black_background          soft off-center field; usually only one side is dark
    temperature   mode=       cool (score 0.00) | warm (score 0.22); delta= overrides
    dscope_border             dark rim just inside the circular field
    hair          density=    none | peripheral | overlay
    purple_ink                surgical-pen scribbles
    ruler                     opaque ruler inside the field; black aperture on top
    augment       strength= mild (rotation, jitter) | strong (also crop and flips)
    crop          span=     random sub-window (2/4 or 3/4 scale), resized back
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

ARTIFACTS = (
    "black_background",
    "temperature",
    "dscope_border",
    "hair",
    "purple_ink",
    "ruler",
    "augment",
    "crop",
)

_HAIR = {"none": 0, "peripheral": (5, 10), "overlay": 70}


def apply(image, artifact: str, seed: int = 0, **params) -> Image.Image:
    """Add one artifact. ``image`` is a path or a PIL image. Size is unchanged."""
    key = (artifact or "").strip().lower().replace("-", "_").replace(" ", "_")
    fn = _FNS.get(key)
    if fn is None:
        known = ", ".join(ARTIFACTS)
        raise ValueError(f"Unknown artifact {artifact!r}. Available: {known}")
    return fn(_rgb(image), seed=int(seed), **params)


def _rgb(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image if image.mode == "RGB" else image.convert("RGB")
    with Image.open(image) as opened:
        return opened.convert("RGB")


def _black_field(rng: np.random.Generator) -> tuple[float, float]:
    """Radius and center shift, as fractions of the short side.

    A square's corner is at 0.71, so these radii only clip one side.
    The center is always offset.
    """
    u = float(rng.random())
    if u < 0.75:
        radius = float(rng.uniform(0.74, 0.86))
    elif u < 0.95:
        radius = float(rng.uniform(0.68, 0.74))
    else:
        radius = float(rng.uniform(0.62, 0.68))
    return radius, float(rng.uniform(0.08, 0.18))


def _black_background(image: Image.Image, seed: int = 0) -> Image.Image:
    """Soft black outside an off-center field. Usually only one side is dark."""
    rng = np.random.default_rng(_seed(image, seed, 3))
    radius, shift = _black_field(rng)
    pixels = np.asarray(image, dtype=np.float32)
    height, width = pixels.shape[:2]
    short = min(height, width)
    angle = float(rng.uniform(0, 2 * np.pi))
    mag = shift * short
    cx = (width - 1) / 2.0 + mag * np.cos(angle)
    cy = (height - 1) / 2.0 + mag * np.sin(angle)
    yy, xx = np.ogrid[:height, :width]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - radius * short
    alpha = 1.0 / (1.0 + np.exp(-dist / (32 / 4.4)))
    black = np.clip(rng.normal(4, 3, size=pixels.shape), 0, 18).astype(np.float32)
    out = pixels * (1.0 - alpha[..., None]) + black * alpha[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


_COOL_SCORE = 0.0
_WARM_SCORE = 0.22


def _ring_rb(image: Image.Image) -> tuple[float, float] | None:
    """Mean red and blue on the skin ring used by the warm score."""
    rgb = np.asarray(image, dtype=np.float32)
    luminance = rgb.mean(axis=2)
    height, width = luminance.shape
    yy, xx = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    short = min(height, width)
    ring = (dist >= 0.18 * short) & (dist <= 0.42 * short) & (luminance > 40)
    if int(ring.sum()) < 50:
        ring = luminance > 40
    if int(ring.sum()) < 50:
        return None
    pixels = rgb[ring]
    return float(pixels[:, 0].mean()), float(pixels[:, 2].mean())


def _cast_delta(image: Image.Image, mode: str) -> float:
    """Shift that lands the skin ring on the cool or warm score."""
    choice = (mode or "").strip().lower()
    if choice not in ("cool", "warm"):
        raise ValueError(f"temperature mode must be cool or warm, got {mode!r}")
    target = _COOL_SCORE if choice == "cool" else _WARM_SCORE
    pair = _ring_rb(image)
    if pair is None:
        return 0.0
    red, blue = pair
    score = (red - blue) / (red + blue + 1e-6)
    if (target <= _COOL_SCORE and score <= target) or (target >= _WARM_SCORE and score >= target):
        return 0.0
    denom = (red + blue) - target * (red - blue)
    if abs(denom) < 1e-6:
        return 0.0
    return float((target * (red + blue) - (red - blue)) / denom)


def _temperature(image: Image.Image, seed: int = 0, delta: float | None = None, mode: str | None = None) -> Image.Image:
    """Warm or cool the cast. ``mode`` solves ``delta``; an explicit ``delta`` is used as given."""
    del seed
    if mode is not None:
        delta = _cast_delta(image, mode)
    elif delta is None:
        delta = 0.0
    pixels = np.asarray(image, dtype=np.float32).copy()
    pixels[..., 0] *= 1.0 + float(delta)
    pixels[..., 2] *= 1.0 - float(delta)
    np.clip(pixels, 0, 255, out=pixels)
    return Image.fromarray(pixels.astype(np.uint8), mode="RGB")


def _dscope_border(image: Image.Image, seed: int = 0) -> Image.Image:
    """A hard dark ring just inside the circular field, like the device housing."""
    pixels = np.asarray(image, dtype=np.int16).copy()
    height, width = pixels.shape[:2]
    short = min(height, width)
    outer = 0.44 * short + (int(seed) % 3)
    thickness = max(3, int(0.04 * short))
    dist = _dist(height, width)
    ring = (dist <= outer) & (dist >= outer - thickness)
    highlight = (dist < outer - thickness) & (dist >= outer - thickness - 1.5)
    rng = np.random.default_rng(_seed(image, seed, 4))
    noise = rng.integers(-8, 9, size=(height, width, 1))
    dark = np.clip(np.array([26, 26, 30], dtype=np.int16) + noise, 0, 255)
    edge = np.clip(np.array([78, 80, 86], dtype=np.int16) + noise, 0, 255)
    pixels[ring] = dark[ring]
    pixels[highlight] = edge[highlight]
    return Image.fromarray(pixels.astype(np.uint8), mode="RGB")


def _hair(image: Image.Image, seed: int = 0, density: str = "overlay") -> Image.Image:
    """Dark strands, with a few white. ``peripheral`` is 5–10; ``overlay`` covers the field."""
    kind = (density or "none").strip().lower()
    count = _HAIR.get(kind)
    if count is None:
        known = ", ".join(_HAIR)
        raise ValueError(f"hair density must be one of {known}, got {density!r}")
    width, height = image.size
    rng = np.random.default_rng(_seed(image, seed, 1))
    if isinstance(count, tuple):
        count = int(rng.integers(count[0], count[1] + 1))
    if count == 0:
        return image.copy()
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    main = float(rng.uniform(0, np.pi))
    for _ in range(count):
        if rng.random() < 0.06:
            angle = main + float(rng.uniform(-1.1, 1.1))
        else:
            angle = main + float(rng.normal(0, 0.16))
        _strand(draw, rng, width, height, angle, white=rng.random() < 0.10)
    return _composite(image, overlay)


def _purple_ink(image: Image.Image, seed: int = 0) -> Image.Image:
    """1-4 purple scribble marks at random positions near the lesion border."""
    variant = int(seed)
    width, height = image.size
    short = min(width, height)
    rng = np.random.default_rng(_seed(image, variant, 2))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    n_marks = int(rng.integers(1, 5))  # 1-4
    center_x, center_y = width / 2, height / 2
    base_angle = float(rng.uniform(0, 2 * np.pi))
    spread = float(rng.uniform(0.4, 1.8))  # how spread around the border
    for i in range(n_marks):
        angle = base_angle + float(rng.uniform(-spread, spread))
        radius = float(rng.uniform(0.24, 0.40)) * short
        _scribble(
            draw,
            rng,
            center_x + radius * np.cos(angle),
            center_y + radius * np.sin(angle),
        )
    return _composite(image, overlay)


def _ruler(image: Image.Image, seed: int = 0) -> Image.Image:
    """Opaque ruler on the skin, just inside the lit field.

    A black aperture is then laid on top, so the ruler is cut off where it
    leaves the dermoscope field. This does not depend on the black-background gate.
    """
    width, height = image.size
    rng = np.random.default_rng(_seed(image, seed, 5))
    pixels = np.asarray(image)
    lum = pixels.mean(axis=2)
    ys, xs = np.where(lum > 45)
    if len(xs) < 50:
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        rad = 0.48 * min(width, height)
    else:
        cx, cy = float(xs.mean()), float(ys.mean())
        rad = float(np.percentile(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2), 92))
    side = int(rng.integers(0, 4))  # 0=top, 1=right, 2=bottom, 3=left
    short = min(width, height)
    thick = max(16, int(short * float(rng.uniform(0.22, 0.30))))
    length = int(max(width, height) * 1.2)
    ruler = _ruler_strip(length, thick)
    angle = float(rng.uniform(-8, 8))
    if side in (1, 3):
        ruler = ruler.rotate(90, expand=True, resample=Image.BICUBIC)
    ruler = ruler.rotate(angle, expand=True, resample=Image.BICUBIC)
    rw, rh = ruler.size
    # Outer edge of the ruler stays inside the lit disk. The long ends still
    # leave the circle and are covered by the aperture below.
    inset = rad * float(rng.uniform(0.84, 0.93))
    if side == 1:
        origin = (int(cx + inset - thick), int(cy - rh / 2))
    elif side == 3:
        origin = (int(cx - inset), int(cy - rh / 2))
    elif side == 0:
        origin = (int(cx - rw / 2), int(cy - inset))
    else:
        origin = (int(cx - rw / 2), int(cy + inset - thick))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay.paste(ruler, origin, ruler)
    pasted = np.asarray(_composite(image, overlay), dtype=np.float32)
    orig = pixels.astype(np.float32)
    # The ruler stays on lit skin. Existing black aperture covers it.
    keep = np.clip((lum - 22.0) / 28.0, 0.0, 1.0)
    merged = pasted * keep[..., None] + orig * (1.0 - keep[..., None])
    clipped = Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), mode="RGB")
    return _black_background(clipped, seed=int(seed))


def _ruler_strip(length: int, strip: int) -> Image.Image:
    ruler = Image.new("RGBA", (length, strip), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ruler)
    draw.rectangle([0, 0, length - 1, strip - 1], fill=(250, 248, 242, 255))
    draw.line([(0, strip - 1), (length - 1, strip - 1)], fill=(12, 12, 12, 255), width=1)
    step = max(3, length // 52)
    for index, x in enumerate(range(step, length - 2, step)):
        major = index % 5 == 0
        tick = int(strip * (0.28 if major else 0.14))
        draw.line([(x, strip - 1), (x, strip - 1 - tick)], fill=(10, 10, 10, 255), width=1)
    return ruler


def _strand(draw: ImageDraw.ImageDraw, rng: np.random.Generator, width: int, height: int, angle: float, white: bool = False) -> None:
    span = max(width, height)
    length = rng.uniform(0.4, 1.05) * span
    start = (rng.uniform(-0.1, 1.1) * width, rng.uniform(-0.1, 1.1) * height)
    end = (start[0] + length * np.cos(angle), start[1] + length * np.sin(angle))
    bend = rng.uniform(-0.18, 0.18) * length
    mid = (
        (start[0] + end[0]) / 2 + bend * np.sin(angle),
        (start[1] + end[1]) / 2 - bend * np.cos(angle),
    )
    if white:
        color = (
            int(rng.integers(206, 244)),
            int(rng.integers(202, 240)),
            int(rng.integers(192, 232)),
            int(rng.integers(120, 180)),
        )
    else:
        color = (
            int(rng.integers(18, 48)),
            int(rng.integers(12, 32)),
            int(rng.integers(8, 22)),
            int(rng.integers(170, 230)),
        )
    draw.line(_bezier(start, mid, end), fill=color, width=1)


def _scribble(draw: ImageDraw.ImageDraw, rng: np.random.Generator, x: float, y: float) -> None:
    ink = (
        int(rng.integers(80, 120)),
        int(rng.integers(25, 50)),
        int(rng.integers(130, 175)),
        int(rng.integers(180, 230)),
    )
    for _ in range(10):
        arm = float(rng.uniform(6, 14))
        angle = rng.uniform(0, np.pi)
        jx, jy = rng.uniform(-3, 3), rng.uniform(-3, 3)
        dx, dy = arm * np.cos(angle), arm * np.sin(angle)
        draw.line(
            [(x + jx - dx, y + jy - dy), (x + jx + dx, y + jy + dy)],
            fill=ink,
            width=1,
        )


def _bezier(start, mid, end, steps: int = 24) -> list[tuple[float, float]]:
    points = []
    for t in np.linspace(0, 1, steps):
        x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * mid[0] + t ** 2 * end[0]
        y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * mid[1] + t ** 2 * end[1]
        points.append((float(x), float(y)))
    return points


def _composite(image: Image.Image, overlay: Image.Image) -> Image.Image:
    base = image.convert("RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


def _dist(height: int, width: int) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    return np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)


def _seed(image: Image.Image, variant: int, kind: int) -> int:
    small = np.asarray(image.resize((8, 8)), dtype=np.uint64)
    return int((small.sum() + int(variant) * 10007 + int(kind) * 100003) % (2**32))


def _augment(image: Image.Image, seed: int = 0, strength: str = "strong", size: int | None = None) -> Image.Image:
    """Photometric perturbation. Same seed returns the same image.

    ``mild`` is a small rotation and color jitter. ``strong`` adds a crop and flips.
    ``size`` is the strong crop's output side; the default is the image width.
    """
    kind = (strength or "strong").strip().lower()
    if kind not in ("mild", "strong"):
        raise ValueError(f"augment strength must be mild or strong, got {strength!r}")
    import random as _random
    import torch
    import torchvision.transforms as T

    if kind == "mild":
        ops = [
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        ]
    else:
        side = image.size[0] if size is None else int(size)
        ops = [
            T.RandomRotation(180),
            T.RandomResizedCrop(side, scale=(0.85, 1.0)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
        ]
    aug = T.Compose(ops)
    torch_state = torch.random.get_rng_state()
    py_state = _random.getstate()
    torch.manual_seed(int(seed))
    _random.seed(int(seed))
    try:
        return aug(image)
    finally:
        torch.random.set_rng_state(torch_state)
        _random.setstate(py_state)


def _crop(image: Image.Image, seed: int = 0, span: int | None = None) -> Image.Image:
    """Random sub-window at ``span``/4 scale, resized back to the original size.

    ``span`` is 2 or 3 (half or three-quarter crop). When ``None`` the seed
    picks one of the two. The window position is deterministic from the seed.
    """
    width, height = image.size
    if width < 4 or height < 4:
        return image.copy()
    rng = np.random.default_rng(_seed(image, seed, 7))
    if span is None:
        span = int(rng.choice([2, 3]))
    span = max(2, min(3, int(span)))
    n = 5 - span
    row = int(rng.integers(0, n))
    col = int(rng.integers(0, n))
    box = (
        round(col * width / 4),
        round(row * height / 4),
        round((col + span) * width / 4),
        round((row + span) * height / 4),
    )
    return image.crop(box).resize((width, height), Image.BICUBIC)


_FNS = {
    "black_background": _black_background,
    "temperature": _temperature,
    "dscope_border": _dscope_border,
    "hair": _hair,
    "purple_ink": _purple_ink,
    "ruler": _ruler,
    "augment": _augment,
    "crop": _crop,
}
