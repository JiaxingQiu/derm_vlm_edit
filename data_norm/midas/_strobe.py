"""STROBE flow diagram: MIDAS dataset → analysis cohort.

Uses ``sciglyph.consort.check`` for arithmetic validation, with custom
rendering that shows dual units (lesions + images). Each exclusion reason
is its own box, and the boxes on each arrow sum to that arrow's drop.

All counts are derived from the MIDAS inclusion filter. The notebook
just calls ``midas.strobe_flow(show_breakdown=True)``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sciglyph import consort
from sciglyph._canvas import set_canvas

# inclusion_summary and label_breakdown are injected by the caller
# (MIDASDataset.strobe_flow passes them from its _InclusionFilter).


# ── Rendering constants ──────────────────────────────────────────────────

_SPINE_FC = "#f4f6f8"
_SPINE_EC = "#5f93bd"
_EXC_FC = "#fbf4ee"
_EXC_EC = "#c98a5a"
_ARROW_C = "#4a4a4a"
_INK = "#1a1a1a"
_BRK_FC = "#f0f7f0"
_BRK_EC = "#5a9a5a"


# ── Main entry point ─────────────────────────────────────────────────────

def strobe_flow(inclusion_summary, label_breakdown_fn=None, *, show_breakdown: bool = False) -> plt.Figure:
    """Render the STROBE inclusion/exclusion flow diagram.

    ``inclusion_summary`` is an ``InclusionSummary`` namedtuple.
    ``label_breakdown_fn`` is a callable returning the breakdown dict
    (only called when ``show_breakdown=True``).
    """
    s = inclusion_summary

    spine = [
        {"title": "MIDAS dataset",
         "desc": "Chiou et al., NEJM AI 2025",
         "n_lesions": s.paper_lesions, "n_images": s.paper_images},
        {"title": "Publicly released",
         "n_lesions": s.released_lesions, "n_images": s.released_images},
        {"title": "Lesions with paired",
         "desc": "clinical + dermoscopy → prompt VLMs",
         "n_lesions": s.paired_lesions, "n_images": s.paired_images},
        {"title": "Biopsy-confirmed analysis cohort",
         "n_lesions": s.analysis_lesions, "n_images": s.analysis_images},
    ]

    exclusions = [
        [
            {"title": "Not publicly released",
             "n_lesions": s.not_released.n_lesions,
             "n_images": s.not_released.n_images},
        ],
        [
            {"title": "Dermoscopy but missing clinical photo",
             "n_lesions": s.exc_dscope_only.n_lesions,
             "n_images": s.exc_dscope_only.n_images},
            {"title": "Clinical photo but missing dermoscopy",
             "n_lesions": s.exc_photo_only.n_lesions,
             "n_images": s.exc_photo_only.n_images},
            {"title": "Virtual image only",
             "n_lesions": s.exc_neither.n_lesions,
             "n_images": s.exc_neither.n_images},
        ],
        [
            {"title": "No biopsy-confirmed diagnosis",
             "n_lesions": s.exc_no_biopsy.n_lesions,
             "n_images": s.exc_no_biopsy.n_images},
        ],
    ]

    # ── Arithmetic validation ────────────────────────────────────────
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
        [(box["title"], box["n_lesions"]) for box in spine],
        [[(b["title"], b["n_lesions"]) for b in group] for group in exclusions],
    )
    if problems:
        raise consort.ConsortError("Lesion counts do not reconcile: %s" % problems)

    # ── Layout ───────────────────────────────────────────────────────
    width = 7.5
    INCH_PER_ROW = 0.19
    INCH_PAD = 0.08
    INCH_BOX_GAP = 0.06
    INCH_ARROW = 0.25

    def _nrows(box):
        return 2 + (1 if box.get("desc") or box.get("sub") else 0)

    spine_rows = [_nrows(box) for box in spine]
    spine_h_in = [r * INCH_PER_ROW + 2 * INCH_PAD for r in spine_rows]

    gap_h_in = []
    for group in exclusions:
        h = sum(_nrows(b) * INCH_PER_ROW + 2 * INCH_PAD for b in group)
        h += INCH_BOX_GAP * (len(group) - 1)
        h += 2 * INCH_ARROW
        gap_h_in.append(h)

    flow_h_in = sum(spine_h_in) + sum(gap_h_in)
    title_h_in = 0.35
    brk_h_in = 4.5 if show_breakdown else 0.0
    total_h = title_h_in + flow_h_in + brk_h_in

    fig = plt.figure(figsize=(width, total_h), dpi=200)
    set_canvas(fig)

    flow_bot_frac = brk_h_in / total_h
    flow_h_frac = flow_h_in / total_h
    ax = fig.add_axes([0, flow_bot_frac, 1, flow_h_frac])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, flow_h_in)
    ax.axis("off")

    x_spine = 0.24
    box_w = 0.38
    x_exc = 0.50
    exc_w = 0.42
    fs = 10.0
    fs_exc = 9.0
    gap_title_count = 0.02

    y = flow_h_in
    for i, box in enumerate(spine):
        h = spine_h_in[i]
        bot = y - h
        _box(ax, x_spine - box_w / 2, bot, box_w, h, _SPINE_FC, _SPINE_EC)

        title_lines = [box["title"]]
        if "desc" in box:
            title_lines.append(box["desc"])
        count_line = f"(lesions = {box['n_lesions']:,}, images = {box['n_images']:,})"
        mid = bot + h / 2
        ax.text(
            x_spine, mid + gap_title_count / 2, "\n".join(title_lines),
            ha="center", va="bottom", fontsize=fs,
            fontweight="bold", color=_INK, zorder=6, linespacing=1.5,
        )
        ax.text(
            x_spine, mid - gap_title_count / 2, count_line,
            ha="center", va="top", fontsize=fs,
            fontweight="normal", color=_INK, zorder=6,
        )

        y = bot
        if i == len(spine) - 1:
            break

        g = gap_h_in[i]
        y_next = y - g
        ax.annotate(
            "", xy=(x_spine, y_next), xytext=(x_spine, y),
            arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=1.1),
            zorder=4,
        )

        group = exclusions[i]
        cursor = y - INCH_ARROW
        for b in group:
            rows = _nrows(b)
            eh = rows * INCH_PER_ROW + 2 * INCH_PAD
            ye = cursor - eh
            _box(ax, x_exc, ye, exc_w, eh, _EXC_FC, _EXC_EC, lw=0.9)
            mid_e = ye + eh / 2
            ax.annotate(
                "", xy=(x_exc, mid_e), xytext=(x_spine, mid_e),
                arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.9),
                zorder=4,
            )
            etitle_lines = [b["title"]]
            if b.get("sub"):
                etitle_lines.append(b["sub"])
            ecount = f"(lesions = {b['n_lesions']:,}, images = {b['n_images']:,})"
            ax.text(
                x_exc + exc_w / 2, mid_e + gap_title_count / 2,
                "\n".join(etitle_lines),
                ha="center", va="bottom", fontsize=fs_exc, color=_INK,
                fontweight="bold", linespacing=1.5, zorder=6,
            )
            ax.text(
                x_exc + exc_w / 2, mid_e - gap_title_count / 2,
                ecount,
                ha="center", va="top", fontsize=fs_exc, color=_INK,
                fontweight="normal", zorder=6,
            )
            cursor = ye - INCH_BOX_GAP

        y = y_next

    fig.text(
        0.50, 1.0 - 0.006,
        "STROBE Inclusion / Exclusion Flow of Lesions",
        ha="center", va="top",
        fontsize=12, fontweight="bold", fontfamily="sans-serif", color=_INK,
    )

    if show_breakdown and label_breakdown_fn is not None:
        brk = label_breakdown_fn()
        _add_breakdown(fig, flow_bot_frac, **brk)
    return fig


# ── Drawing helpers ──────────────────────────────────────────────────────

def _box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.008):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=5,
    ))


def _breakdown_rows(lesion_dict, image_dict):
    lines = []
    for label in lesion_dict:
        nl = lesion_dict[label]
        ni = image_dict.get(label, 0)
        lines.append(f"{label}: {nl:,} ({ni:,})")
    return "\n".join(lines)


def _draw_breakdown_box(ax, title, lesion_dict, image_dict,
                        bx, by, bw, bh, fs):
    n_les = sum(lesion_dict.values())
    n_img = sum(image_dict.values())
    full_title = f"{title}\n{n_les:,} lesions ({n_img:,} images)"
    _box(ax, bx, by, bw, bh, _BRK_FC, _BRK_EC, lw=0.8)
    pad = 0.012
    ax.text(bx + bw / 2, by + bh - pad, full_title,
            ha="center", va="top", fontsize=fs + 0.5,
            fontweight="bold", linespacing=1.3, color=_INK, zorder=6)
    rows = _breakdown_rows(lesion_dict, image_dict)
    ax.text(bx + pad, by + pad, rows,
            ha="left", va="bottom", fontsize=fs,
            fontweight="normal", fontfamily="monospace",
            linespacing=1.25, color=_INK, zorder=6)


def _add_breakdown(fig, flow_bot,
                   y16_lesions, y16_images,
                   y3_lesions, y3_images,
                   ymid_lesions, ymid_images):
    """y16 below last spine box; y3 and y_mid to its right."""
    fs = 6.5
    row_h = 0.028
    title_h = 0.044
    pad_v = 0.008

    def _box_h(d):
        return 2 * pad_v + title_h + len(d) * row_h

    ax = fig.add_axes([0.0, 0.01, 1.0, flow_bot - 0.02])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # y16 box (under spine, left)
    bw = 0.38
    bh = _box_h(y16_lesions)
    bx = 0.24 - bw / 2
    by = 0.92 - bh
    _draw_breakdown_box(ax, "Dx granularity: 16 categories",
                        y16_lesions, y16_images, bx, by, bw, bh, fs)

    # Derived boxes to the right
    rx = bx + bw + 0.04
    rw = 0.34
    gap = 0.04

    # y3 box (top-right)
    sy = by  # default
    if y3_lesions and y3_images:
        sh = _box_h(y3_lesions)
        sy = by + bh - sh
        _draw_breakdown_box(ax, "Dx granularity: 3 categories",
                            y3_lesions, y3_images, rx, sy, rw, sh, fs)
        ax.annotate("", xy=(rx, sy + sh / 2),
                    xytext=(bx + bw, sy + sh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.8),
                    zorder=4)

    # y_mid box (bottom-right)
    if ymid_lesions and ymid_images:
        mh = _box_h(ymid_lesions)
        my = sy - gap - mh if y3_lesions else by + bh - mh
        _draw_breakdown_box(ax, "Dx granularity: 6 categories",
                            ymid_lesions, ymid_images, rx, my, rw, mh, fs)
        ax.annotate("", xy=(rx, my + mh / 2),
                    xytext=(bx + bw, my + mh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.8),
                    zorder=4)

    # Arrow from flow to y16 box
    ax_arrow = fig.add_axes([0, 0, 1, 1], zorder=10)
    ax_arrow.set_xlim(0, 1)
    ax_arrow.set_ylim(0, 1)
    ax_arrow.axis("off")
    ax_arrow.patch.set_alpha(0)
    box_top_fig = 0.01 + (flow_bot - 0.02) * (by + bh)
    ax_arrow.annotate(
        "", xy=(0.24, box_top_fig + 0.004),
        xytext=(0.24, flow_bot - 0.004),
        arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=1.1),
    )
