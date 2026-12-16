"""STROBE flow diagram: MIDAS dataset → analysis cohort.

Uses ``sciglyph.consort.check`` for arithmetic validation, with custom
rendering that shows dual units (lesions + images). Each exclusion reason
is its own box, and the boxes on each arrow sum to that arrow's drop.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sciglyph import consort
from sciglyph._canvas import set_canvas

_SPINE_FC = "#f4f6f8"
_SPINE_EC = "#5f93bd"
_EXC_FC = "#fbf4ee"
_EXC_EC = "#c98a5a"
_ARROW_C = "#4a4a4a"
_INK = "#1a1a1a"
_MUTE = "#5a5a5a"


def strobe_flow(
    n_lesions_paper: int = 1290,
    n_images_paper: int = 3830,
    n_lesions_available: int = 1181,
    n_images_available: int = 3357,
    n_lesions_biopsy: int = 961,
    n_images_biopsy: int = 2873,
    n_lesions_analysis: int = 949,
    n_images_analysis: int = 2858,
    n_lesions_not_released: int = 107,
    n_images_not_released: int = 414,
    n_lesions_no_image: int = 2,
    n_images_no_image: int = 4,
    n_images_missing_clinical: int = 46,
    n_images_clinical_kept: int = 31,
    n_images_missing_virtual: int = 9,
    n_lesions_dscope_only: int = 8,
    n_images_dscope_only: int = 8,
    n_lesions_clinical_only: int = 4,
    n_images_clinical_only: int = 7,
    show_y16: bool = False,
    y16_lesions: dict[str, int] | None = None,
    y16_images: dict[str, int] | None = None,
) -> plt.Figure:
    """Render the STROBE flow. Returns the matplotlib Figure."""
    if show_y16 and (y16_lesions is None or y16_images is None):
        raise ValueError("y16_lesions and y16_images required when show_y16=True")

    # Paper → lesions that have an image file. The xlsx stop (1,183 / 3,416)
    # is not its own box: "not released" and "no image released" share one arrow.
    # A missing second clinical photo does not remove the lesion, so it is not
    # an exclusion. Those files are inside the release-file gap below.
    n_images_file_missing = (
        n_images_paper
        - n_images_not_released
        - n_images_no_image
        - n_images_available
    )
    # clinical_kept is the subset of missing clinical files whose lesion
    # still has another clinical photo. It is not its own exclusion.
    if n_images_missing_clinical + n_images_missing_virtual != n_images_file_missing:
        raise consort.ConsortError(
            "Missing release files %d + %d != %d"
            % (n_images_missing_clinical, n_images_missing_virtual, n_images_file_missing)
        )
    if n_images_clinical_kept > n_images_missing_clinical:
        raise consort.ConsortError("clinical_kept exceeds missing clinical files")
    n_images_unbiopsied = n_images_available - n_images_biopsy

    spine = [
        {"title": "MIDAS dataset",
         "desc": "Chiou et al., NEJM AI 2025",
         "n_lesions": n_lesions_paper, "n_images": n_images_paper},
        {"title": "Publicly released lesions",
         "n_lesions": n_lesions_available, "n_images": n_images_available},
        {"title": "Biopsy-confirmed diagnoses",
         "n_lesions": n_lesions_biopsy, "n_images": n_images_biopsy},
        {"title": "Analysis cohort",
         "desc": "Paired clinical + dermoscopy",
         "n_lesions": n_lesions_analysis, "n_images": n_images_analysis},
    ]

    # One dict per box. n_lesions == 0 is a missing file of a lesion that stays.
    exclusions = [
        [
            {"title": "Not in public release",
             "n_lesions": n_lesions_not_released,
             "n_images": n_images_not_released},
            {"title": "No image released",
             "n_lesions": n_lesions_no_image,
             "n_images": n_images_no_image},
            {"title": "Image file not on disk",
             "sub": "lesion still included",
             "n_lesions": 0,
             "n_images": n_images_file_missing},
        ],
        [
            {"title": "Unbiopsied contralateral controls",
             "sub": "no histopathology",
             "n_lesions": n_lesions_available - n_lesions_biopsy,
             "n_images": n_images_unbiopsied},
        ],
        [
            {"title": "No clinical photo left",
             "sub": "dermoscopy file only",
             "n_lesions": n_lesions_dscope_only,
             "n_images": n_images_dscope_only},
            {"title": "No dermoscopy image",
             "n_lesions": n_lesions_clinical_only,
             "n_images": n_images_clinical_only},
        ],
    ]

    for i, group in enumerate(exclusions):
        lesion_drop = spine[i]["n_lesions"] - spine[i + 1]["n_lesions"]
        image_drop = spine[i]["n_images"] - spine[i + 1]["n_images"]
        lesion_sum = sum(b["n_lesions"] for b in group)
        image_sum = sum(b["n_images"] for b in group)
        if lesion_sum != lesion_drop or image_sum != image_drop:
            raise consort.ConsortError(
                "Branch %d does not sum: lesions %d vs drop %d, images %d vs drop %d"
                % (i + 1, lesion_sum, lesion_drop, image_sum, image_drop)
            )
    problems = consort.check(
        [(s["title"], s["n_lesions"]) for s in spine],
        [[(b["title"], b["n_lesions"]) for b in group] for group in exclusions],
    )
    if problems:
        raise consort.ConsortError("Lesion counts do not reconcile: %s" % problems)

    # ── Layout ────────────────────────────────────────────────────────
    width = 10.5
    line_h = 0.030
    pad = 0.016
    box_gap = 0.012

    def _nrows(box):
        rows = 2  # title + count
        if box.get("sub"):
            rows += 1
        return rows

    spine_rows = [3 + (1 if "desc" in s else 0) for s in spine]
    spine_h = [r * line_h + 2 * pad for r in spine_rows]
    gap_h = []
    for group in exclusions:
        h = sum(_nrows(b) * line_h + 2 * pad for b in group)
        h += box_gap * (len(group) - 1)
        gap_h.append(h + 0.02)

    raw_total = sum(spine_h) + sum(gap_h)
    scale = 1.0 / raw_total
    spine_h = [h * scale for h in spine_h]
    gap_h = [h * scale for h in gap_h]

    title_h = 0.55
    y16_h = 4.2 if show_y16 else 0.0
    base_h = 16.0
    total_h = title_h + base_h + y16_h

    fig = plt.figure(figsize=(width, total_h), dpi=200)
    set_canvas(fig)

    flow_bot = y16_h / total_h
    flow_hfrac = base_h / total_h
    ax = fig.add_axes([0, flow_bot, 1, flow_hfrac])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    x_spine = 0.24
    box_w = 0.42
    x_exc = 0.50
    exc_w = 0.46
    fs = 12.0
    fs_exc = 11.0
    fs_img = 10.5

    y = 1.0
    for i, s in enumerate(spine):
        h = spine_h[i]
        bot = y - h
        _box(ax, x_spine - box_w / 2, bot, box_w, h, _SPINE_FC, _SPINE_EC)

        lines = [s["title"]]
        if "desc" in s:
            lines.append(s["desc"])
        cy = bot + h / 2 + 0.010 * scale
        ax.text(
            x_spine, cy, "\n".join(lines),
            ha="center", va="center", fontsize=fs,
            fontweight="bold", color=_INK, zorder=6, linespacing=1.45,
        )
        count_y = cy - 0.018 * scale * len(lines)
        ax.text(
            x_spine, count_y, f"(n = {s['n_lesions']:,})",
            ha="center", va="center", fontsize=fs, color=_INK, zorder=6,
        )
        ax.text(
            x_spine, count_y - 0.014 * scale,
            f"({s['n_images']:,} images)",
            ha="center", va="center", fontsize=fs_img,
            color=_MUTE, style="italic", zorder=6,
        )

        y = bot
        if i == len(spine) - 1:
            break

        g = gap_h[i]
        y_next = y - g
        ax.annotate(
            "", xy=(x_spine, y_next), xytext=(x_spine, y),
            arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=1.1),
            zorder=4,
        )

        group = exclusions[i]
        # Stack one box per reason, top to bottom, inside the gap.
        cursor = y - 0.008
        for b in group:
            rows = _nrows(b)
            eh = (rows * line_h + 2 * pad) * scale
            ye = cursor - eh
            _box(ax, x_exc, ye, exc_w, eh, _EXC_FC, _EXC_EC, lw=0.9)
            mid = ye + eh / 2
            ax.annotate(
                "", xy=(x_exc, mid), xytext=(x_spine, mid),
                arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.9),
                zorder=4,
            )

            if b["n_lesions"] > 0:
                count = f"(n = {b['n_lesions']:,}, images = {b['n_images']:,})"
            else:
                count = f"(images = {b['n_images']:,})"
            text_lines = [b["title"]]
            if b.get("sub"):
                text_lines.append(b["sub"])
            text_lines.append(count)

            text_y = ye + eh - pad * scale
            first = True
            for line in text_lines:
                ax.text(
                    x_exc + exc_w / 2, text_y, line,
                    ha="center", va="top", fontsize=fs_exc, color=_INK,
                    fontweight="bold" if first else "normal",
                    zorder=6,
                )
                text_y -= line_h * scale * 1.15
                first = False
            cursor = ye - box_gap * scale

        y = y_next

    fig.text(
        0.24, 1.0 - 0.008,
        "STROBE Inclusion / Exclusion Flow of Lesions",
        ha="center", va="top",
        fontsize=16, fontweight="bold", fontfamily="sans-serif", color=_INK,
    )

    if show_y16:
        _add_y16_box(fig, y16_lesions, y16_images, flow_bot)
    return fig


def _box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.008):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=5,
    ))


def _add_y16_box(fig, y16_lesions, y16_images, flow_bottom_frac):
    total_l = sum(y16_lesions.values())
    total_i = sum(y16_images.values())
    lines = [
        "Biopsy-confirmed 16-category",
        f"{total_l:,} lesions ({total_i:,} images)",
        "",
    ]
    for label in y16_lesions:
        entry = f"{label}: {y16_lesions[label]:,} lesions ({y16_images.get(label, 0):,} images)"
        lines.append(textwrap.fill(entry, width=55))
    body = "\n".join(lines)

    ax = fig.add_axes([0.0, 0.01, 1.0, flow_bottom_frac - 0.02])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box_w = 0.48
    box_x = 0.24 - box_w / 2
    _box(ax, box_x, 0.03, box_w, 0.90, _SPINE_FC, _SPINE_EC)
    ax.text(
        box_x + box_w / 2, 0.90, body,
        ha="center", va="top", fontsize=10.0, fontfamily="sans-serif",
        linespacing=1.35, color=_INK, zorder=6,
    )

    ax_arrow = fig.add_axes([0, 0, 1, 1], zorder=10)
    ax_arrow.set_xlim(0, 1)
    ax_arrow.set_ylim(0, 1)
    ax_arrow.axis("off")
    ax_arrow.patch.set_alpha(0)
    box_top_fig = 0.01 + (flow_bottom_frac - 0.02) * 0.93
    ax_arrow.annotate(
        "",
        xy=(0.24, box_top_fig + 0.004),
        xytext=(0.24, flow_bottom_frac - 0.004),
        arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=1.1),
    )
