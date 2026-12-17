"""STROBE flow diagram: MIDAS dataset → analysis cohort.

Uses ``sciglyph.consort.check`` for arithmetic validation, with custom
rendering that shows dual units (lesions + images). Each exclusion reason
is its own box, and the boxes on each arrow sum to that arrow's drop.

``compute_counts(parquet_path)`` derives every number from the parquet so
the notebook only needs two calls: ``counts = compute_counts(...)`` then
``strobe_flow(**counts)``.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sciglyph import consort
from sciglyph._canvas import set_canvas


# ── Count derivation ──────────────────────────────────────────────────

# Paper constants (Chiou et al., NEJM AI 2025).
_PAPER_LESIONS = 1290
_PAPER_IMAGES = 3830
_XLSX_LESIONS = 1183
_XLSX_IMAGES = 3416


def compute_counts(
    parquet_path: str | Path,
    y16_to_y3: dict[str, str],
    y16_to_ymid: dict[str, str],
) -> dict:
    """Derive every STROBE count from ``midas_share.parquet``.

    Returns a dict that can be unpacked straight into ``strobe_flow(**counts)``.
    """
    raw = pd.read_parquet(
        parquet_path, columns=["lesion_id", "y16", "lesion_distance"],
    )
    n_lesions_disk = raw["lesion_id"].nunique()
    n_images_disk = len(raw)

    images = raw.dropna(subset=["y16"]).copy()
    images["y3"] = images["y16"].map(y16_to_y3)
    images["y_mid"] = images["y16"].map(y16_to_ymid)

    lesion_has_y16 = raw.groupby("lesion_id")["y16"].apply(
        lambda s: s.notna().any()
    )
    n_lesions_biopsy = int(lesion_has_y16.sum())
    n_images_biopsy = len(images)

    # Analysis cohort: biopsy-confirmed with both clinical + dermoscopy.
    biopsy_df = raw[raw["y16"].notna()].copy()
    mods = biopsy_df.groupby("lesion_id")["lesion_distance"].apply(set)
    has_clin = mods.apply(lambda s: "6in" in s or "1ft" in s)
    has_dscope = mods.apply(lambda s: "dscope" in s)
    has_both = has_clin & has_dscope

    analysis_lids = has_both[has_both].index
    analysis_rows = biopsy_df[biopsy_df["lesion_id"].isin(analysis_lids)]

    exc_mods = mods[~has_both]
    dscope_only = exc_mods.apply(
        lambda s: "dscope" in s and "6in" not in s and "1ft" not in s
    )
    n_dscope_only = int(dscope_only.sum())
    n_clinical_only = int((~exc_mods.apply(lambda s: "dscope" in s)).sum())

    exc_rows = biopsy_df[biopsy_df["lesion_id"].isin(exc_mods.index)]
    n_img_dscope_only = len(
        exc_rows[exc_rows["lesion_id"].isin(dscope_only[dscope_only].index)]
    )
    n_img_clinical_only = len(exc_rows) - n_img_dscope_only

    # Breakdowns on the analysis set via the labeled images table.
    a_img = images[images["lesion_id"].isin(analysis_lids)]
    a_les = a_img.drop_duplicates("lesion_id")

    return dict(
        n_lesions_paper=_PAPER_LESIONS,
        n_images_paper=_PAPER_IMAGES,
        n_lesions_available=n_lesions_disk,
        n_images_available=n_images_disk,
        n_lesions_biopsy=n_lesions_biopsy,
        n_images_biopsy=n_images_biopsy,
        n_lesions_analysis=len(analysis_lids),
        n_images_analysis=len(analysis_rows),
        n_lesions_not_released=_PAPER_LESIONS - _XLSX_LESIONS,
        n_images_not_released=_PAPER_IMAGES - _XLSX_IMAGES,
        n_lesions_no_image=_XLSX_LESIONS - n_lesions_disk,
        n_images_no_image=4,  # 2 fully-lost virtual-only controls
        n_images_missing_clinical=46,
        n_images_missing_virtual=9,
        n_lesions_dscope_only=n_dscope_only,
        n_images_dscope_only=n_img_dscope_only,
        n_lesions_clinical_only=n_clinical_only,
        n_images_clinical_only=n_img_clinical_only,
        y16_lesions=a_les["y16"].value_counts().to_dict(),
        y16_images=a_img["y16"].value_counts().to_dict(),
        y3_lesions=a_les["y3"].value_counts().to_dict(),
        y3_images=a_img["y3"].value_counts().to_dict(),
        ymid_lesions=a_les["y_mid"].value_counts().to_dict(),
        ymid_images=a_img["y_mid"].value_counts().to_dict(),
    )

_SPINE_FC = "#f4f6f8"
_SPINE_EC = "#5f93bd"
_EXC_FC = "#fbf4ee"
_EXC_EC = "#c98a5a"
_ARROW_C = "#4a4a4a"
_INK = "#1a1a1a"
_MUTE = "#5a5a5a"


_BRK_FC = "#f0f7f0"
_BRK_EC = "#5a9a5a"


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
    show_breakdown: bool = False,
    y16_lesions: dict[str, int] | None = None,
    y16_images: dict[str, int] | None = None,
    y3_lesions: dict[str, int] | None = None,
    y3_images: dict[str, int] | None = None,
    ymid_lesions: dict[str, int] | None = None,
    ymid_images: dict[str, int] | None = None,
) -> plt.Figure:
    """Render the STROBE flow. Returns the matplotlib Figure."""
    if show_breakdown and (y16_lesions is None or y16_images is None):
        raise ValueError("y16/y3/ymid dicts required when show_breakdown=True")

    # Paper → released lesions: one exclusion box for everything that
    # didn't make it (not released + no image file + partial file loss).
    n_lesions_excluded = n_lesions_paper - n_lesions_available
    n_images_excluded = n_images_paper - n_images_available
    n_images_unbiopsied = n_images_available - n_images_biopsy

    spine = [
        {"title": "MIDAS dataset",
         "desc": "Chiou et al., NEJM AI 2025",
         "n_lesions": n_lesions_paper, "n_images": n_images_paper},
        {"title": "Publicly released",
         "n_lesions": n_lesions_available, "n_images": n_images_available},
        {"title": "Biopsy-confirmed diagnoses",
         "n_lesions": n_lesions_biopsy, "n_images": n_images_biopsy},
        {"title": "Lesions with VLM responses",
         "desc": "Paired clinical + dermoscopy",
         "n_lesions": n_lesions_analysis, "n_images": n_images_analysis},
    ]

    exclusions = [
        [
            {"title": "Not publicly released",
             "n_lesions": n_lesions_excluded,
             "n_images": n_images_excluded},
        ],
        [
            {"title": "No histopathology available",
             "n_lesions": n_lesions_available - n_lesions_biopsy,
             "n_images": n_images_unbiopsied},
        ],
        [
            {"title": "Dermoscopy but missing clinical photo",
             "n_lesions": n_lesions_dscope_only,
             "n_images": n_images_dscope_only},
            {"title": "Clinical photo but missing dermoscopy",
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

    # ── Layout (all heights in inches, then converted) ──────────────
    width = 7.5
    INCH_PER_ROW = 0.19     # one text row (~10pt)
    INCH_PAD = 0.08         # vertical padding inside a box
    INCH_BOX_GAP = 0.06     # between stacked exclusion boxes
    INCH_ARROW = 0.25       # arrow segment between spine boxes

    def _nrows(box):
        rows = 2
        if box.get("sub"):
            rows += 1
        return rows

    spine_rows = [2 + (1 if "desc" in s else 0) for s in spine]
    spine_h_in = [r * INCH_PER_ROW + 2 * INCH_PAD for r in spine_rows]

    gap_h_in = []
    for group in exclusions:
        h = sum(_nrows(b) * INCH_PER_ROW + 2 * INCH_PAD for b in group)
        h += INCH_BOX_GAP * (len(group) - 1)
        h += 2 * INCH_ARROW  # arrow above + below exclusion cluster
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

    gap_title_count = 0.02  # inches between title and count line

    y = flow_h_in      # start from top
    for i, s in enumerate(spine):
        h = spine_h_in[i]
        bot = y - h
        _box(ax, x_spine - box_w / 2, bot, box_w, h, _SPINE_FC, _SPINE_EC)

        title_lines = [s["title"]]
        if "desc" in s:
            title_lines.append(s["desc"])
        count_line = f"(lesions = {s['n_lesions']:,}, images = {s['n_images']:,})"
        mid = bot + h / 2
        ax.text(
            x_spine, mid + gap_title_count / 2, "\n".join(title_lines),
            ha="center", va="bottom", fontsize=fs,
            fontweight="bold", color=_INK, zorder=6, linespacing=1.5,
        )
        ax.text(
            x_spine, mid - gap_title_count / 2,
            count_line,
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
            mid = ye + eh / 2
            ax.annotate(
                "", xy=(x_exc, mid), xytext=(x_spine, mid),
                arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.9),
                zorder=4,
            )

            etitle_lines = [b["title"]]
            if b.get("sub"):
                etitle_lines.append(b["sub"])
            ecount = f"(lesions = {b['n_lesions']:,}, images = {b['n_images']:,})"
            ax.text(
                x_exc + exc_w / 2, mid + gap_title_count / 2,
                "\n".join(etitle_lines),
                ha="center", va="bottom", fontsize=fs_exc, color=_INK,
                fontweight="bold", linespacing=1.5, zorder=6,
            )
            ax.text(
                x_exc + exc_w / 2, mid - gap_title_count / 2,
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

    if show_breakdown:
        _add_breakdown(fig, flow_bot_frac,
                       y16_lesions, y16_images,
                       y3_lesions, y3_images,
                       ymid_lesions, ymid_images)
    return fig


def _box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.008):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=5,
    ))


def _breakdown_rows(lesion_dict, image_dict):
    """Format left-aligned breakdown rows."""
    lines = []
    for label in lesion_dict:
        nl = lesion_dict[label]
        ni = image_dict.get(label, 0)
        lines.append(f"{label}: {nl:,} lesions ({ni:,} images)")
    return "\n".join(lines)


def _draw_breakdown_box(ax, title, lesion_dict, image_dict,
                        bx, by, bw, bh, fs):
    """Draw one green breakdown box with bold title and left-aligned rows."""
    _box(ax, bx, by, bw, bh, _BRK_FC, _BRK_EC, lw=0.8)
    pad = 0.012
    ax.text(bx + bw / 2, by + bh - pad, title,
            ha="center", va="top", fontsize=fs + 0.5,
            fontweight="bold", linespacing=1.3, color=_INK, zorder=6)
    rows = _breakdown_rows(lesion_dict, image_dict)
    ax.text(bx + pad, by + pad, rows,
            ha="left", va="bottom", fontsize=fs,
            fontweight="normal", fontfamily="monospace",
            linespacing=1.25, color=_INK, zorder=6)


def _add_breakdown(fig, flow_bot,
                   y16_l, y16_i, y3_l, y3_i, ymid_l, ymid_i):
    """y16 below last spine box; y3 and y_mid to its right."""
    fs = 6.5
    row_h = 0.028          # per data row in breakdown axes coords
    title_h = 0.022        # space for bold title
    pad_v = 0.008          # top/bottom padding inside box

    def _box_h(d):
        return 2 * pad_v + title_h + len(d) * row_h

    ax = fig.add_axes([0.0, 0.01, 1.0, flow_bot - 0.02])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ── y16 box (under spine, left) ──
    bw = 0.46
    bh = _box_h(y16_l)
    bx = 0.24 - bw / 2
    by = 0.92 - bh
    _draw_breakdown_box(ax, "Dx granularity: 16 categories",
                        y16_l, y16_i, bx, by, bw, bh, fs)

    # ── derived boxes to the right of y16 ──
    rx = bx + bw + 0.04
    rw = 0.42
    gap = 0.04

    # ── y3 box (top-right) ──
    if y3_l and y3_i:
        sh = _box_h(y3_l)
        sy = by + bh - sh  # top-aligned with y16
        _draw_breakdown_box(ax, "Dx granularity: 3 categories",
                            y3_l, y3_i, rx, sy, rw, sh, fs)
        ax.annotate("", xy=(rx, sy + sh / 2),
                    xytext=(bx + bw, sy + sh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=_ARROW_C, lw=0.8),
                    zorder=4)

    # ── y_mid box (bottom-right) ──
    if ymid_l and ymid_i:
        mh = _box_h(ymid_l)
        my = sy - gap - mh if y3_l else by + bh - mh
        _draw_breakdown_box(ax, "Dx granularity: 6 categories",
                            ymid_l, ymid_i, rx, my, rw, mh, fs)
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
