"""Plotly figure builders for the human-edit viz."""

from __future__ import annotations

from typing import Optional

# Axis starts at 0. Review numbers are 1-based, so the first review sits at 1.
REVIEW_X_RANGE = [0, 102]


def arrow_timeline(
    transitions: list[dict],
    categories: list[str],
    colors: dict[str, str],
    *,
    x_field: str = "annotation_index",
    color_by: str = "human_label",
    n_annotations: int = 100,
    title: str = "",
    rank_num: int = 1,
    show_gt_stars: bool = False,
) -> dict:
    """Arrow plot: each edit is a vertical arrow from model → human label.

    Arrows are uniformly colored by either the starting (model) or ending
    (human) label, selected via *color_by*.

    Returns a Plotly figure dict (JSON-serializable).
    """
    cat_to_y = {cat: i for i, cat in enumerate(categories)}

    # Group transitions by the color_by field for a clean legend
    groups: dict[str, list[dict]] = {}
    for t in transitions:
        key = t.get(color_by) or "<unknown>"
        groups.setdefault(key, []).append(t)

    traces = []
    for label in categories:
        if label not in groups:
            continue
        items = groups[label]
        color = colors.get(label, "#888")

        xs, ys_src, ys_tgt = [], [], []
        hovers, thumbs = [], []
        for t in items:
            x = t[x_field] + 1
            y_src = cat_to_y.get(t["model_label"])
            y_tgt = cat_to_y.get(t["human_label"])
            if y_src is None or y_tgt is None:
                continue
            xs.append(x)
            ys_src.append(y_src)
            ys_tgt.append(y_tgt)
            mr = t.get("model_reasoning", "")
            hr = t.get("human_reasoning", "")
            reason_block = ""
            if mr or hr:
                reason_block = "<div style='margin-top:6px;font-size:11px'>"
                if mr:
                    reason_block += f"<span style='color:#999'><b>Model reasoning:</b></span> <span style='color:#888'>{mr}</span>"
                if mr and hr:
                    reason_block += "<br>"
                if hr:
                    reason_block += f"<b>Human reasoning:</b> {hr}"
                reason_block += "</div>"
            edit_type_raw = t.get("edit_type", "")
            edit_badge = {
                "replaced": " <span style='color:#8b3a9f;font-size:10px'>[replaced]</span>",
                "reordered": " <span style='color:#8b3a9f;font-size:10px'>[reordered]</span>",
                "reordered_and_replaced": " <span style='color:#8b3a9f;font-size:10px'>[reordered + replaced]</span>",
            }.get(edit_type_raw, "")
            hovers.append(
                f"<b>{t['case_id']}</b><br>"
                f"Edit #{t['edit_index'] + 1}, review #{t['annotation_index'] + 1}"
                f"<div style='margin-top:6px;font-size:11px'>"
                f"<span style='color:#999'><b>Model #{rank_num} Dx:</b></span> <span style='color:#888'>{t['model_top1']}</span><br>"
                f"<b>Human #{rank_num} Dx:</b> {t['human_top1_raw']}{edit_badge}"
                f"</div>"
                + reason_block
            )
            thumbs.append(t.get("case_id", ""))

        # Arrow shafts (one trace per group so legend works)
        shaft_x, shaft_y = [], []
        for x, ys, yt in zip(xs, ys_src, ys_tgt):
            shaft_x.extend([x, x, None])
            shaft_y.extend([ys, yt, None])

        traces.append({
            "type": "scatter",
            "x": shaft_x,
            "y": shaft_y,
            "mode": "lines",
            "line": {"color": color, "width": 2},
            "name": label,
            "legendgroup": label,
            "showlegend": True,
            "hoverinfo": "skip",
        })

        # Arrowheads (triangle at the human-label end, direction-aware)
        head_symbols = [
            "triangle-up" if yt > ys else "triangle-down"
            for ys, yt in zip(ys_src, ys_tgt)
        ]
        custom = [[h, cid] for h, cid in zip(hovers, thumbs)]
        traces.append({
            "type": "scatter",
            "x": xs,
            "y": ys_tgt,
            "mode": "markers",
            "marker": {"symbol": head_symbols, "size": 9, "color": color},
            "name": label,
            "legendgroup": label,
            "showlegend": False,
            "hoverinfo": "text",
            "text": [""] * len(xs),
            "hoverlabel": {"bgcolor": "rgba(0,0,0,0)", "bordercolor": "rgba(0,0,0,0)", "font": {"size": 1, "color": "rgba(0,0,0,0)"}},
            "customdata": custom,
        })

        # Base dots (small circle at the model-label end)
        traces.append({
            "type": "scatter",
            "x": xs,
            "y": ys_src,
            "mode": "markers",
            "marker": {"symbol": "circle", "size": 4, "color": color},
            "name": label,
            "legendgroup": label,
            "showlegend": False,
            "hoverinfo": "skip",
        })

    # Ground-truth biopsy stars (small, yellow, semi-transparent)
    gt_xs, gt_ys, gt_hover = [], [], []
    if show_gt_stars:
        for t in transitions:
            gt = t.get("gt_label")
            if gt is None or gt not in cat_to_y:
                continue
            x = t[x_field] + 1
            gt_xs.append(x)
            gt_ys.append(cat_to_y[gt])
            gt_hover.append(
                f"<b>Biopsy ground truth:</b> {gt}<br>"
                f"Case: {t['case_id']}"
            )
    has_gt = bool(gt_xs)
    if has_gt:
        traces.append({
            "type": "scatter",
            "x": gt_xs,
            "y": gt_ys,
            "mode": "markers",
            "marker": {
                "symbol": "star",
                "size": 10,
                "color": "rgba(255, 215, 0, 0.45)",
                "line": {"color": "rgba(200, 160, 0, 0.6)", "width": 1},
            },
            "name": "Biopsy GT",
            "legendgroup": "_gt",
            "showlegend": False,
            "hoverinfo": "text",
            "text": gt_hover,
        })

    n_cats = len(categories)

    # Grey background for the unannotated region (n_annotations .. 100)
    shapes = []
    if n_annotations < 100:
        shapes.append({
            "type": "rect",
            "xref": "x", "x0": n_annotations + 1, "x1": 101,
            "yref": "y", "y0": -0.65, "y1": n_cats - 0.35,
            "fillcolor": "rgba(0,0,0,0.06)",
            "line": {"width": 0},
            "layer": "below",
        })

    # Colored y-axis labels (replaces default ticks + legend)
    y_labels = []
    for cat, yi in cat_to_y.items():
        y_labels.append({
            "x": -0.01, "xref": "paper", "xanchor": "right",
            "y": yi, "yref": "y", "yanchor": "middle",
            "text": f"<b>{cat}</b>",
            "font": {"color": colors.get(cat, "#888"), "size": 13},
            "showarrow": False,
        })

    layout = {
        "title": {"text": title},
        "xaxis": {
            "title": "Review index",
            "range": list(REVIEW_X_RANGE),
            "zeroline": False,
        },
        "yaxis": {
            "tickvals": list(range(n_cats)),
            "ticktext": [""] * n_cats,
            "title": "",
            "range": [-0.65, n_cats - 0.35],
            "zeroline": False,
            "gridwidth": 1,
            "gridcolor": "#eee",
        },
        "annotations": y_labels + ([{
            "x": 1.0, "xref": "paper", "xanchor": "right",
            "y": 1.0, "yref": "paper", "yanchor": "top",
            "text": "<span style='color:goldenrod'>★</span> Biopsy Diagnosis",
            "font": {"size": 12, "color": "#888"},
            "showarrow": False,
            "bgcolor": "rgba(255,255,255,0.8)",
            "borderpad": 3,
        }] if has_gt else []),
        "shapes": shapes,
        "hovermode": "closest",
        "plot_bgcolor": "#fff",
        "showlegend": False,
        "height": max(350, 60 * len(categories)),
        "margin": {"l": 160, "r": 30, "t": 50, "b": 60},
    }

    return {"data": traces, "layout": layout}


def review_time_line(
    points: list[dict],
    *,
    n_annotations: int = 100,
    title: str = "",
) -> dict:
    """Line of total time elapsed on each review, against review index."""
    xs = [p["annotation_index"] + 1 for p in points]
    ys = [p["duration_seconds"] for p in points]
    hover = [
        f"Review #{p['annotation_index'] + 1}<br>"
        f"{p['case_id']}<br>"
        f"{p['duration_seconds']:.1f} s"
        for p in points
    ]
    traces = [{
        "type": "scatter",
        "x": xs,
        "y": ys,
        "mode": "lines+markers",
        "line": {"color": "#555", "width": 1.5},
        "marker": {"size": 5, "color": "#555"},
        "name": "Time elapsed",
        "text": hover,
        "hovertemplate": "%{text}<extra></extra>",
    }]
    shapes = []
    if n_annotations < 100:
        shapes.append({
            "type": "rect",
            "xref": "x", "x0": n_annotations + 1, "x1": 101,
            "yref": "paper", "y0": 0, "y1": 1,
            "fillcolor": "rgba(0,0,0,0.06)",
            "line": {"width": 0},
            "layer": "below",
        })
    layout = {
        "title": {"text": title},
        "xaxis": {
            "title": "Review index",
            "range": list(REVIEW_X_RANGE),
            "zeroline": False,
        },
        "yaxis": {
            "title": "Time elapsed (s)",
            "rangemode": "tozero",
            "gridcolor": "#eee",
        },
        "shapes": shapes,
        "hovermode": "closest",
        "plot_bgcolor": "#fff",
        "showlegend": False,
        "height": 260,
        "margin": {"l": 160, "r": 30, "t": 50, "b": 60},
    }
    return {"data": traces, "layout": layout}


def transition_heatmap(
    matrix: list[list[int]],
    row_labels: list[str],
    col_labels: list[str],
    *,
    title: str = "Transition heatmap",
) -> dict:
    """model_label (rows) × human_label (cols) count heatmap."""
    traces = [{
        "type": "heatmap",
        "z": matrix,
        "x": col_labels,
        "y": row_labels,
        "colorscale": "Blues",
        "hovertemplate": "Model: %{y}<br>Human: %{x}<br>Count: %{z}<extra></extra>",
        "showscale": True,
        "text": matrix,
        "texttemplate": "%{text}",
    }]
    layout = {
        "title": {"text": title},
        "xaxis": {"title": "Human corrected", "side": "bottom"},
        "yaxis": {"title": "Model predicted", "autorange": "reversed"},
        "height": max(300, 50 * len(row_labels) + 100),
        "margin": {"l": 160, "r": 30, "t": 50, "b": 100},
    }
    return {"data": traces, "layout": layout}


def cumulative_area(
    running: dict[str, list[int]],
    categories: list[str],
    colors: dict[str, str],
    *,
    title: str = "Cumulative corrected-label composition",
) -> dict:
    """Stacked area of corrected labels over edit index."""
    traces = []
    for cat in reversed(categories):
        vals = running.get(cat, [])
        if not vals or max(vals) == 0:
            continue
        traces.append({
            "type": "scatter",
            "x": list(range(len(vals))),
            "y": vals,
            "mode": "lines",
            "stackgroup": "one",
            "name": cat,
            "line": {"color": colors.get(cat, "#888"), "width": 0.5},
            "fillcolor": colors.get(cat, "#888"),
        })
    layout = {
        "title": {"text": title},
        "xaxis": {"title": "Edit index"},
        "yaxis": {"title": "Cumulative count"},
        "hovermode": "x unified",
        "height": 300,
        "margin": {"l": 60, "r": 30, "t": 50, "b": 60},
        "legend": {"orientation": "h", "y": -0.2},
    }
    return {"data": traces, "layout": layout}


def edit_rate_line(
    indices: list[int],
    rates: list[float],
    window: int,
    *,
    title: str = "",
) -> dict:
    """Rolling edit rate over annotation index."""
    traces = [{
        "type": "scatter",
        "x": indices,
        "y": rates,
        "mode": "lines",
        "line": {"color": "#555", "width": 1.5},
        "fill": "tozeroy",
        "fillcolor": "rgba(100,100,100,0.1)",
        "name": f"Edit rate (window={window})",
    }]
    layout = {
        "title": {"text": title or f"Edit rate (rolling window={window})"},
        "xaxis": {"title": "Review index"},
        "yaxis": {"title": "Edit rate", "range": [0, 1]},
        "height": 220,
        "margin": {"l": 60, "r": 30, "t": 50, "b": 50},
    }
    return {"data": traces, "layout": layout}
