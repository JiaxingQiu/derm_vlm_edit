"""STROBE flow diagram: MIDAS dataset → analysis cohort.

Uses ``sciglyph.consort.check`` for arithmetic validation, with custom
rendering that shows dual units (lesions + images) and clean formatting.

Usage::

    from strobe import strobe_flow
    fig = strobe_flow(show_y16=True, y16_lesions=..., y16_images=...)
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sciglyph import consort
from sciglyph._canvas import set_canvas

# ── Palette (matches sciglyph) ───────────────────────────────────────────
_SPINE_FC = "#f4f6f8"
_SPINE_EC = "#5f93bd"
_EXC_FC = "#fbf4ee"
_EXC_EC = "#c98a5a"
_ARROW_C = "#4a4a4a"
_INK = "#1a1a1a"
_MUTE = "#5a5a5a"


def strobe_flow(
    # Box 1: MIDAS paper
    n_lesions_paper: int = 1290,
    n_images_paper: int = 3830,
    # Box 2: Stanford public release (available on disk)
    n_lesions_available: int = 1181,
    n_images_available: int = 3357,
    # Box 3: Biopsy-confirmed
    n_lesions_biopsy: int = 961,
    n_images_biopsy: int = 2873,
    # Box 4: Analysis cohort (paired clinical + dermoscopy)
    n_lesions_analysis: int = 949,
    n_images_analysis: int = 2858,
    # ── Exclusion 1 sub-details ──
    n_lesions_not_released: int = 107,
    n_images_not_released: int = 414,
    n_lesions_fully_lost: int = 2,
    n_images_fully_lost: int = 4,
    n_lesions_partial: int = 46,
    n_images_partial: int = 55,
    n_partial_clinical: int = 39,
    n_partial_virtual: int = 7,
    # ── Exclusion 3 sub-details ──
    n_lesions_dscope_only: int = 8,
    n_images_dscope_only: int = 8,
    n_lesions_clinical_only: int = 4,
    n_images_clinical_only: int = 7,
    # ── 16-category breakdown ──
    show_y16: bool = False,
    y16_lesions: dict[str, int] | None = None,
    y16_images: dict[str, int] | None = None,
) -> plt.Figure:
    """Render the STROBE inclusion / exclusion flow with dual units.

    Arithmetic validation via ``sciglyph.consort.check`` on lesion counts.
    Returns the matplotlib Figure.
    """
    if show_y16 and (y16_lesions is None or y16_images is None):
        raise ValueError("y16_lesions and y16_images required when show_y16=True")

    # ── Spine data ────────────────────────────────────────────────────
    spine = [
        {"title": "MIDAS dataset",
         "desc": "Chiou et al., NEJM AI 2025",
         "n_lesions": n_lesions_paper, "n_images": n_images_paper},
        {"title": "Stanford public release (available)",
         "n_lesions": n_lesions_available, "n_images": n_images_available},
        {"title": "Biopsy-confirmed diagnoses",
         "n_lesions": n_lesions_biopsy, "n_images": n_images_biopsy},
        {"title": "Analysis cohort",
         "desc": "Paired clinical + dermoscopy",
         "n_lesions": n_lesions_analysis, "n_images": n_images_analysis},
    ]

    # ── Exclusion data (for rendering) ────────────────────────────────
    # Each exclusion is a list of (text, lesions_excluded, images_excluded).
    # Partial modality loss excludes 0 lesions but >0 images.
    exc1_lesions_total = n_lesions_not_released + n_lesions_fully_lost
    exc1_images_total = n_images_not_released + n_images_fully_lost + n_images_partial

    exclusions = [
        # Exc 1: public release + file availability (combined)
        [
            (f"Not in public release\n(Cleveland Clinic)",
             n_lesions_not_released, n_images_not_released),
            (f"Image files fully unavailable",
             n_lesions_fully_lost, n_images_fully_lost),
            (f"Partial modality loss\n"
             f"({n_partial_clinical} clinical, {n_partial_virtual} virtual;\n"
             f" {n_lesions_partial} lesions, 0 dermoscopy lost)",
             0, n_images_partial),
        ],
        # Exc 2: unbiopsied controls
        [
            ("Unbiopsied contralateral controls\n(no histopathology)",
             n_lesions_available - n_lesions_biopsy,
             n_images_available - n_images_biopsy),
        ],
        # Exc 3: missing paired modality
        [
            (f"No clinical photo\n(dermoscopy only)",
             n_lesions_dscope_only, n_images_dscope_only),
            (f"No dermoscopy\n(clinical only)",
             n_lesions_clinical_only, n_images_clinical_only),
        ],
    ]

    # ── Validate arithmetic (lesion level) ────────────────────────────
    _spine_check = [(s["title"], s["n_lesions"]) for s in spine]
    _exc_check = [
        [(r, nl) for r, nl, _ in group]
        for group in exclusions
    ]
    problems = consort.check(_spine_check, _exc_check)
    if problems:
        raise consort.ConsortError(
            "Lesion counts do not reconcile: %s" % problems
        )

    # ── Layout constants ──────────────────────────────────────────────
    width = 8.5
    n = len(spine)
    line_h = 0.030
    pad = 0.018

    # Spine box heights
    spine_rows = []
    for s in spine:
        rows = 3  # title + count + images
        if "desc" in s:
            rows += 1
        spine_rows.append(rows)
    spine_h = [(r * line_h + 2 * pad) for r in spine_rows]

    # Exclusion gap heights
    gap_h = []
    for group in exclusions:
        total_lines = 0
        for reason, _, _ in group:
            total_lines += 1 + reason.count("\n")
        total_lines += 1  # image count line
        gap_h.append(max(0.08, total_lines * line_h + 2.5 * pad))

    raw_total = sum(spine_h) + sum(gap_h)
    scale = 1.0 / raw_total
    spine_h = [h * scale for h in spine_h]
    gap_h = [h * scale for h in gap_h]

    title_h = 0.55
    y16_h = 4.0 if show_y16 else 0.0
    base_h = max(7.0, sum(spine_rows) * 0.50)
    total_h = title_h + base_h + y16_h

    fig = plt.figure(figsize=(width, total_h), dpi=200)
    set_canvas(fig)

    flow_bot = y16_h / total_h
    flow_hfrac = base_h / total_h
    ax = fig.add_axes([0, flow_bot, 1, flow_hfrac])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ── Draw ──────────────────────────────────────────────────────────
    x_spine = 0.24
    box_w = 0.42
    x_exc = 0.52
    exc_w = 0.44
    fs = 8.0
    fs_exc = 7.0
    fs_img = 6.2

    y = 1.0
    for i, s in enumerate(spine):
        h = spine_h[i]
        bot = y - h

        # Spine box
        _box(ax, x_spine - box_w / 2, bot, box_w, h, _SPINE_FC, _SPINE_EC)

        # Bold title (+ optional description)
        lines = [s["title"]]
        if "desc" in s:
            lines.append(s["desc"])
        title_text = "\n".join(lines)
        cy = bot + h / 2 + 0.012 * scale
        ax.text(
            x_spine, cy, title_text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold", color=_INK, zorder=6, linespacing=1.5,
        )

        # Lesion count
        count_y = cy - 0.020 * scale * len(lines)
        ax.text(
            x_spine, count_y,
            f"(n = {s['n_lesions']:,})",
            ha="center", va="center", fontsize=fs,
            color=_INK, zorder=6,
        )

        # Image count (italic, muted)
        ax.text(
            x_spine, count_y - 0.016 * scale,
            f"({s['n_images']:,} images)",
            ha="center", va="center", fontsize=fs_img,
            color=_MUTE, style="italic", zorder=6,
        )

        y = bot
        if i == n - 1:
            break

        # Arrow down
        g = gap_h[i]
        y_next = y - g
        ax.annotate(
            "", xy=(x_spine, y_next), xytext=(x_spine, y),
            arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=1.1),
            zorder=4,
        )

        # Exclusion box
        group = exclusions[i]
        eh = g - 0.008
        ye = y_next + 0.004
        y_mid = ye + eh / 2
        _box(ax, x_exc, ye, exc_w, eh, _EXC_FC, _EXC_EC, lw=0.9)

        # Horizontal arrow
        ax.annotate(
            "", xy=(x_exc, y_mid), xytext=(x_spine, y_mid),
            arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.9),
            zorder=4,
        )

        # Reason lines
        first = True
        text_y = ye + eh - pad * scale * 0.7
        for reason, nl, ni in group:
            if nl > 0:
                line_text = f"{reason} (n = {nl:,})"
            else:
                line_text = reason
            ax.text(
                x_exc + 0.016, text_y,
                line_text,
                ha="left", va="top", fontsize=fs_exc, color=_INK,
                fontweight="bold" if first else "normal",
                zorder=6, linespacing=1.45,
            )
            n_lines = 1 + reason.count("\n")
            text_y -= n_lines * line_h * scale * 1.05
            first = False

        # Total image exclusion for this group
        total_exc_images = sum(ni for _, _, ni in group)
        ax.text(
            x_exc + 0.016, ye + pad * scale * 0.4,
            f"({total_exc_images:,} images)",
            ha="left", va="bottom", fontsize=fs_img,
            color=_MUTE, style="italic", zorder=6,
        )

        y = y_next

    # ── Title ─────────────────────────────────────────────────────────
    fig.text(
        0.24, 1.0 - 0.01,
        "STROBE Inclusion / Exclusion Flow of Lesions",
        ha="center", va="top",
        fontsize=13, fontweight="bold", fontfamily="sans-serif",
        color=_INK,
    )

    if show_y16:
        _add_y16_box(fig, y16_lesions, y16_images, flow_bot)

    return fig


# ── helpers ───────────────────────────────────────────────────────────────

def _box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.010):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=5,
    ))


def _add_y16_box(fig, y16_lesions, y16_images, flow_bottom_frac):
    """Draw the 16-category box below the main flow."""
    total_l = sum(y16_lesions.values())
    total_i = sum(y16_images.values())

    wrap_w = 55
    header = (
        f"Biopsy-confirmed 16-category\n"
        f"{total_l:,} lesions ({total_i:,} images)"
    )
    lines = [header, ""]
    for label in y16_lesions:
        nl = y16_lesions[label]
        ni = y16_images.get(label, 0)
        entry = f"{label}: {nl:,} lesions ({ni:,} images)"
        lines.append(textwrap.fill(entry, width=wrap_w))
    body = "\n".join(lines)

    ax = fig.add_axes([0.0, 0.01, 1.0, flow_bottom_frac - 0.02])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w = 0.50
    box_x = 0.24 - box_w / 2
    box_y = 0.03
    box_h = 0.90

    _box(ax, box_x, box_y, box_w, box_h, _SPINE_FC, _SPINE_EC)
    ax.text(
        box_x + box_w / 2, box_y + box_h - 0.03, body,
        ha="center", va="top",
        fontsize=7.0, fontfamily="sans-serif",
        linespacing=1.35, color=_INK, zorder=6,
    )

    # Arrow connecting flow to y16 box
    ax_arrow = fig.add_axes([0, 0, 1, 1], zorder=10)
    ax_arrow.set_xlim(0, 1)
    ax_arrow.set_ylim(0, 1)
    ax_arrow.axis("off")
    ax_arrow.patch.set_alpha(0)

    box_top_fig = 0.01 + (flow_bottom_frac - 0.02) * (box_y + box_h)
    ax_arrow.annotate(
        "",
        xy=(0.24, box_top_fig + 0.005),
        xytext=(0.24, flow_bottom_frac - 0.005),
        arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=1.1),
    )
