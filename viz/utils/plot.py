"""Plotly scatter of a 2-D layout.

Hovering a point enlarges that dot and its nearest neighbors and previews their
thumbnails in one row under the plot. Clicking pins that row. Clicking empty
plot releases the pin. A dashed line joins each highlighted dot to its thumbnail.
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative

from .cases import AI_LABEL_COLUMNS
from .paths import CACHE, OUT, REPO

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from reasonedit.encoders.images import load_rgb

_BASE_COLUMNS = {
    "y16": "diagnosis (y16)",
    "y_mid": "morphologic group (y_mid)",
    "y3": "benign / malignant",
    "x_skintype": "skin type",
    "demo_fitzpatrick_skintype": "Fitzpatrick",
    "x_location": "body site",
    "patient_id": "patient",
}


def _build_columns():
    cols = dict(_BASE_COLUMNS)
    cols.update(AI_LABEL_COLUMNS)
    return cols


COLUMNS = _build_columns()
_PALETTE = qualitative.Dark24 + qualitative.Light24
_UNKNOWN = "#d0d0d0"
_LEGEND_LIMIT = 24
_BASE, _NEAR, _FOCUS = 7, 16, 24


def show(df, xy, idx, dist, *, encoder: str, layout: str, color: str = "y16", draw_edges=None):
    """Show the layout in the notebook and save ``viz/out/{encoder}_{mode}_{layout}.html``."""
    if color not in COLUMNS:
        raise ValueError(f"color must be one of {tuple(COLUMNS)}, got {color!r}")
    mode = str(df["image_mode"].iloc[0])
    if draw_edges is None:
        draw_edges = layout.strip().lower() == "knn"
    xy = np.asarray(xy, dtype=np.float64)
    idx = np.asarray(idx)
    dist = np.asarray(dist, dtype=np.float64)

    colors, legends = {}, {}
    for column in COLUMNS:
        colors[column], legends[column] = _paint(df[column].astype(str))
    figure, marker = _figure(
        df, xy, idx, colors[color], draw_edges,
        title=f"{encoder} · {mode} · {layout}",
        color_name=color,
    )
    thumbs = _thumbs(df)
    path = OUT / f"{encoder.strip().lower()}_{mode}_{layout.strip().lower()}.html"
    page = _page(figure, marker, df, thumbs, idx, dist, colors, legends, color, xy)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    print(f"[plot] {path}")
    _display(path)
    return figure


def _display(path):
    """Show the interactive HTML in a notebook iframe (no-op outside notebooks)."""
    try:
        from IPython.display import display, HTML
        # Use relative path from the notebook (viz/) to the output (viz/out/)
        rel = "out/" + path.name
        display(HTML(
            f'<iframe src="{rel}" width="100%" height="820" '
            f'style="border:1px solid #ddd;border-radius:6px" '
            f'sandbox="allow-scripts allow-same-origin"></iframe>'
        ))
    except Exception:
        pass


def rank_labels(labels) -> list[str]:
    """Most common label first. Ties break alphabetically, the same way as the count table."""
    counts: dict[str, int] = {}
    for label in labels:
        counts[str(label)] = counts.get(str(label), 0) + 1
    return sorted(counts, key=lambda name: (-counts[name], name))


def _paint(labels):
    ranked = rank_labels(labels)
    colored = [name for name in ranked if name != "unknown"]
    lut = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(colored)}
    lut["unknown"] = _UNKNOWN
    painted = [lut[str(label)] for label in labels]
    if len(ranked) > _LEGEND_LIMIT:
        return painted, None
    return painted, [(lut[name], name) for name in ranked]


def _hover_texts(df, color_name: str = "y16") -> list[str]:
    """Hover line: case id, the active color, then y16 when the color is something else."""
    values = df[color_name].astype(str) if color_name in df.columns else None
    diagnoses = df["y16"].astype(str) if "y16" in df.columns else None
    texts = []
    for i, row in enumerate(df.itertuples(index=False)):
        lines = [f"<b>{html.escape(str(row.case_id))}</b>"]
        if values is not None:
            lines.append(html.escape(str(values.iloc[i])))
        if color_name != "y16" and diagnoses is not None:
            lines.append(html.escape(str(diagnoses.iloc[i])))
        lines.append(
            f"{html.escape(str(row.x_skintype))} · {html.escape(str(row.x_location))}"
        )
        lines.append(f"patient {html.escape(str(row.patient_id))}")
        texts.append("<br>".join(lines))
    return texts


def _figure(df, xy, idx, color, draw_edges, title, color_name: str = "y16"):
    figure = go.Figure()
    if draw_edges:
        xs, ys = _segments(xy, idx)
        figure.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color="rgba(170,170,170,0.5)", width=0.7),
            hoverinfo="skip", showlegend=False,
        ))
    text = _hover_texts(df, color_name)
    figure.add_trace(go.Scatter(
        x=xy[:, 0], y=xy[:, 1], mode="markers",
        marker=dict(color=color, size=_BASE, opacity=0.92),
        text=text, hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))
    marker = len(figure.data) - 1
    figure.add_trace(go.Scatter(
        x=[], y=[], mode="markers",
        marker=dict(size=_FOCUS, line=dict(width=1, color="#222")),
        hoverinfo="skip", showlegend=False,
    ))
    figure.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.01),
        height=680, width=920,
        hovermode="closest",
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x"),
    )
    return figure, marker


def _segments(xy, idx):
    xs, ys, seen = [], [], set()
    for i, neighbors in enumerate(idx):
        for j in neighbors:
            j = int(j)
            edge = (i, j) if i < j else (j, i)
            if edge in seen:
                continue
            seen.add(edge)
            xs += [xy[i, 0], xy[j, 0], None]
            ys += [xy[i, 1], xy[j, 1], None]
    return xs, ys


def _thumbs(df, size=144):
    mode = str(df["image_mode"].iloc[0])
    ids = df["case_id"].astype(str).tolist()
    path = CACHE / f"thumbs_{mode}_s256.npz"
    if path.exists():
        blob = np.load(path, allow_pickle=True)
        saved = [str(case_id) for case_id in blob["case_id"]]
        position = {case_id: i for i, case_id in enumerate(saved)}
        if all(case_id in position for case_id in ids):
            return [bytes(blob["jpeg"][position[case_id]]) for case_id in ids]
    jpegs = []
    for image_path in df["path"]:
        image = load_rgb(image_path)
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        image.close()
        jpegs.append(buffer.getvalue())
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, case_id=np.array(ids), jpeg=np.array(jpegs, dtype=object))
    return jpegs


def _field(row, column: str) -> str:
    index = getattr(row, "index", None)
    if index is not None and column in index:
        return str(row[column])
    fields = getattr(row, "_fields", None)
    if fields is not None and column in fields:
        return str(getattr(row, column))
    return ""


def _marks(row, other, color: str = "y16") -> str:
    bits = []
    if color != "y16":
        left = _field(row, color)
        if left and left == _field(other, color) and left.lower() not in ("unknown", "nan", "none", ""):
            bits.append("same " + COLUMNS.get(color, color))
    diagnosis = _field(row, "y16")
    if diagnosis and diagnosis == _field(other, "y16") and diagnosis != "unknown":
        bits.append("same diagnosis")
    patient = _field(row, "patient_id")
    if patient and patient == _field(other, "patient_id") and patient != "unknown":
        bits.append("same patient")
    if not bits:
        return ""
    return "<br><span style='color:#1a7f37'>" + ", ".join(bits) + "</span>"


def _page(figure, marker, df, thumbs, idx, dist, colors, legends, color, xy) -> str:
    points = []
    for i, row in enumerate(df.itertuples(index=False)):
        neighbors = []
        for neighbor, distance in zip(idx[i], dist[i]):
            other = df.iloc[int(neighbor)]
            neighbors.append({
                "i": int(neighbor),
                "dist": f"{float(distance):.1f}",
                "mark": _marks(row, other, color),
            })
        points.append({
            "src": "data:image/jpeg;base64," + base64.b64encode(thumbs[i]).decode(),
            "x": float(xy[i, 0]),
            "y": float(xy[i, 1]),
            "case_id": str(row.case_id),
            "y16": html.escape(str(row.y16)),
            "label": html.escape(str(df.iloc[i][color])) if color in df.columns else html.escape(str(row.y16)),
            "skin": html.escape(str(row.x_skintype)),
            "site": html.escape(str(row.x_location)),
            "neighbors": neighbors,
        })
    payload = {
        "color": color,
        "marker": marker,
        "highlight": marker + 1,
        "base": _BASE,
        "near": _NEAR,
        "focus": _FOCUS,
        "columns": COLUMNS,
        "colors": colors,
        "legends": legends,
        "points": points,
    }
    page = figure.to_html(full_html=True, include_plotlyjs=True, div_id="embedmap")
    page = page.replace('<div style="height:100%; width:100%;">', '<div style="width:100%;">', 1)
    page = page.replace('id="embedmap" class="plotly-graph-div" style="height:100%; width:100%;"',
                        'id="embedmap" class="plotly-graph-div" style="width:100%;"', 1)
    return page.replace("</body>", _PAGE.replace("__DATA__", json.dumps(payload)) + "</body>")


_PAGE = r"""
<style>
  #wrap { position: relative; }
  #bar { margin: 4px 24px 8px; font: 13px sans-serif; }
  #legend { margin: 0 24px 8px; }
  #links { position: absolute; left: 0; top: 0; pointer-events: none; overflow: visible; }
  #panel { margin: 8px 24px 28px; font-family: sans-serif; }
  #panel .row { display: flex; flex-wrap: nowrap; gap: 8px; align-items: flex-start; overflow-x: auto; }
  #panel figure { margin: 0; width: 104px; flex: 0 0 104px; }
  #panel img { width: 104px; height: 104px; object-fit: cover; border-radius: 6px; background: #eee; border: 2px solid transparent; }
  #panel figcaption { font-size: 11px; line-height: 1.3; margin-top: 4px; }
</style>
<div id="wrap">
<div id="bar">color <select id="colorby"></select> <button id="unpin" type="button" disabled>Release</button></div>
<div id="legend"></div>
<svg id="links"></svg>
<div id="panel"><p id="hint" style="color:#666">Hover previews the thumbnails. Click a dot to pin them. Click it again, click empty plot, or press Release.</p></div>
</div>
<script>
const DATA = __DATA__;
const colorby = document.getElementById("colorby");
let column = DATA.color;
let pinned = -1;
let hovering = -1;
const hint = document.getElementById("hint").outerHTML;
Object.keys(DATA.columns).forEach((key) => {
  const option = document.createElement("option");
  option.value = key;
  option.textContent = DATA.columns[key];
  option.selected = key === DATA.color;
  colorby.appendChild(option);
});
function legend(name) {
  const box = document.getElementById("legend");
  const items = DATA.legends[name];
  if (!items) {
    box.innerHTML = "<span style='color:#666;font:12px sans-serif'>Too many levels to list. Hover a point to read its label.</span>";
    return;
  }
  box.innerHTML = "<div style='font:12px sans-serif;line-height:1.7'>" + items.map(
    ([swatch, label]) => `<span style="margin-right:12px;white-space:nowrap"><i style="background:${swatch};width:9px;height:9px;display:inline-block;border-radius:2px;margin-right:4px"></i>${label}</span>`
  ).join("") + "</div>";
}
function card(slot, point, caption) {
  return `<figure id="card-${slot}"><img src="${point.src}"><figcaption>${caption}</figcaption></figure>`;
}
function pointCaption(point) {
  const value = point.label || point.y16;
  const diagnosis = point.label && point.label !== point.y16 ? `<br>${point.y16}` : "";
  return `<b>${point.case_id}</b><br>${value}${diagnosis}<br>${point.skin} · ${point.site}`;
}
function render(i) {
  const point = DATA.points[i];
  const head = pointCaption(point);
  const neighbors = point.neighbors.map((neighbor, rank) => {
    const other = DATA.points[neighbor.i];
    return card(rank + 1, other, `${neighbor.dist} · ${pointCaption(other)}${neighbor.mark}`);
  }).join("");
  document.getElementById("panel").innerHTML = `<div class="row">${card(0, point, head)}${neighbors}</div>`;
}
function pixel(i) {
  const gd = document.getElementById("embedmap");
  const xa = gd._fullLayout.xaxis;
  const ya = gd._fullLayout.yaxis;
  const point = DATA.points[i];
  return [xa._offset + xa.l2p(point.x), ya._offset + ya.l2p(point.y)];
}
function drawLines(i) {
  const wrap = document.getElementById("wrap");
  const svg = document.getElementById("links");
  const plot = document.getElementById("embedmap");
  svg.setAttribute("width", wrap.scrollWidth);
  svg.setAttribute("height", wrap.scrollHeight);
  const origin = wrap.getBoundingClientRect();
  const plotBox = plot.getBoundingClientRect();
  const point = DATA.points[i];
  const slots = [i, ...point.neighbors.map((neighbor) => neighbor.i)];
  const lines = slots.map((index, slot) => {
    const card = document.getElementById("card-" + slot);
    if (!card) return "";
    const [px, py] = pixel(index);
    const box = card.getBoundingClientRect();
    const x1 = plotBox.left - origin.left + px;
    const y1 = plotBox.top - origin.top + py;
    const x2 = box.left + box.width / 2 - origin.left;
    const y2 = box.top - origin.top;
    const color = DATA.colors[column][index];
    const width = slot === 0 ? 1.8 : 1.1;
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" stroke-dasharray="5 4"/>`;
  }).join("");
  svg.innerHTML = lines;
}
function indexOf(point) {
  if (!point) return null;
  if (point.curveNumber === DATA.highlight && point.customdata != null) return point.customdata;
  if (point.curveNumber !== DATA.marker) return null;
  const index = point.pointNumber != null ? point.pointNumber : point.pointIndex;
  return index == null ? null : index;
}
function after(done) {
  return done && done.then ? done : Promise.resolve();
}
function showHighlight(i) {
  const point = DATA.points[i];
  const ids = [i, ...point.neighbors.map((neighbor) => neighbor.i)];
  return after(Plotly.restyle("embedmap", {
    x: [ids.map((j) => DATA.points[j].x)],
    y: [ids.map((j) => DATA.points[j].y)],
    customdata: [ids],
    "marker.size": [ids.map((_, rank) => rank === 0 ? DATA.focus : DATA.near)],
    "marker.color": [ids.map((j) => DATA.colors[column][j])],
  }, [DATA.highlight]));
}
function clearHighlight() {
  return after(Plotly.restyle("embedmap", {x: [[]], y: [[]]}, [DATA.highlight]));
}
let pending = null;
let busy = false;
function apply(i) {
  pending = i;
  if (busy) return;
  busy = true;
  const step = () => {
    const next = pending;
    pending = null;
    if (next == null) { busy = false; return; }
    hovering = next;
    render(next);
    showHighlight(next).then(() => {
      try { drawLines(next); } catch (error) {}
      if (pending != null) step();
      else busy = false;
    }).catch(() => { busy = false; });
  };
  step();
}
const unpin = document.getElementById("unpin");
function release() {
  pinned = -1;
  hovering = -1;
  pending = null;
  unpin.disabled = true;
  document.getElementById("links").innerHTML = "";
  document.getElementById("panel").innerHTML = hint;
  clearHighlight();
}
function pin(i) {
  if (pinned === i) { release(); return; }
  pinned = i;
  unpin.disabled = false;
  apply(i);
}
unpin.onclick = () => { if (pinned >= 0) release(); };
colorby.onchange = () => {
  column = colorby.value;
  Plotly.restyle("embedmap", {"marker.color": [DATA.colors[column]]}, [DATA.marker]);
  legend(column);
  if (hovering >= 0) showHighlight(hovering).then(() => drawLines(hovering));
};
legend(column);
let pointClick = false;
function bind() {
  const plot = document.getElementById("embedmap");
  if (!plot || !plot.on) { setTimeout(bind, 50); return; }
  plot.on("plotly_hover", (event) => {
    if (pinned >= 0) return;
    const index = indexOf(event.points && event.points[0]);
    if (index == null || index === hovering) return;
    apply(index);
  });
  plot.on("plotly_click", (event) => {
    const index = indexOf(event.points && event.points[0]);
    if (index == null) return;
    pointClick = true;
    pin(index);
  });
  plot.addEventListener("click", () => {
    setTimeout(() => {
      if (pointClick) { pointClick = false; return; }
      if (pinned >= 0) release();
    }, 0);
  });
  plot.on("plotly_relayout", () => { if (hovering >= 0) drawLines(hovering); });
}
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && pinned >= 0) release();
});
window.addEventListener("resize", () => { if (hovering >= 0) drawLines(hovering); });
bind();
</script>
"""
