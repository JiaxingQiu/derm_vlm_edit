"""Local page for the cached embedding plots.

The geometry is three choices: pretrained encoder, image editor, and
label-Y finetune. Train label picks the Y checkpoint. Color is the
retrieval partition and does not change the embeddings. Run loads a
cached combo. If that combo is missing it starts one with overwrite
off, so an existing checkpoint is resumed and an existing embedding
file is left in place.

    python /scratch/jq2uw/MME/derm_vlm_edit/run/viz_encoder/interface/app.py

Then open http://127.0.0.1:7860 . From a laptop, forward that port first.
"""

from __future__ import annotations

import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import plotly.io as pio
from PIL import Image

HERE = Path(__file__).resolve().parent
VIZ = HERE.parent
REPO = VIZ.parent.parent
sys.path.insert(0, str(VIZ))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from edit_encoder.edit.combo import (  # noqa: E402
    boxes_path,
    label_of,
    load as load_combo,
    locate,
    menu,
    model_name,
    normalize,
    run as run_combo,
)
from edit_encoder.edit.learn_y.data import known_mask, label_column  # noqa: E402
from data_norm.image_norm import load_rgb  # noqa: E402
from utils.cases import MODES, cases  # noqa: E402
from utils.geom import LAYOUTS, knn, project  # noqa: E402
from utils.plot import COLUMNS, _BASE, _FOCUS, _NEAR, _figure, _hover_texts, _marks, _paint, rank_labels  # noqa: E402

INDEX = HERE / "index.html"
_PLOTLY_PKG = Path(pio.__file__).resolve().parents[1] / "package_data" / "plotly.min.js"
_PLOTLY_IO = Path(pio.__file__).resolve().parent / "package_data" / "plotly.min.js"
PLOTLY_JS = _PLOTLY_PKG if _PLOTLY_PKG.exists() else _PLOTLY_IO
assert PLOTLY_JS.exists(), f"plotly.min.js not found at {PLOTLY_JS}"
_PLOTLY_BYTES = PLOTLY_JS.read_bytes()
K = 5
SEED = 0

_view = {
    "df": None,
    "idx": None,
    "dist": None,
    "marker": 0,
    "encoded": None,
    "xy": None,
    "encoder_name": None,
    "pretrained": None,
    "image_edit": None,
    "y_edit": None,
    "train_label": "y16",
    "layout": None,
    "label": None,
    "boxes": None,  # {case_id: (x, y, w, h, thumb_w, thumb_h)} for image-editor encoders
}
_layouts: dict = {}
_thumbs: dict = {}
_run_gen = 0
_run_lock = threading.Lock()
_encoder_cache: dict = {}  # name -> loaded model


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Embedding interface at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


def _meta():
    catalog = menu()
    return {
        "pretrained": catalog["pretrained"],
        "image_edits": catalog["image"],
        "y_edits": catalog["y"],
        "modes": list(MODES),
        "layouts": list(LAYOUTS),
        "columns": COLUMNS,
        "train_labels": {"y16": "y16", "y_mid": "y_mid", "y3": "y3"},
        "ready": catalog["ready"],
        "image_editors": _image_editors(),
    }


def _image_editors() -> list[str]:
    from edit_image import available

    return list(available())


class _LogTee:
    """Copy training logs to the original stdout and to the page."""

    def __init__(self, original, send):
        self._original = original
        self._send = send
        self._buf = ""

    def write(self, text):
        self._original.write(text)
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self):
        self._original.flush()
        if self._buf.strip():
            self._emit(self._buf)
            self._buf = ""

    def _emit(self, line):
        line = line.strip()
        if not line or self._send is None:
            return
        try:
            self._send(json.dumps({"progress": line}))
        except OSError:
            self._send = None


def _ensure_cached(pretrained, image, y, mode, train_label, eval_label, top_k_eval, send):
    """Load path when the embeddings exist. Otherwise run with overwrite off."""
    name = _display_name(pretrained, image, y, train_label)
    if locate(pretrained, image, y, mode, train_label=train_label) is not None:
        send(json.dumps({"progress": f"Using the cached {name} embeddings."}))
        return
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("A combo is already running. Wait for that run to finish, then try again.")
    send(json.dumps({"progress": f"No cache for {name}. Running with overwrite off."}))
    tee = _LogTee(sys.stdout, send)
    previous = sys.stdout
    sys.stdout = tee
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        run_combo(
            pretrained=pretrained,
            image=image,
            y=y,
            mode=mode,
            device=device,
            seed=42,
            batch_size=32,
            overwrite=False,
            train_y=train_label,
            eval_y=eval_label,
            top_k_eval=top_k_eval,
        )
    finally:
        sys.stdout = previous
        tee.flush()
        _run_lock.release()
    if locate(pretrained, image, y, mode, train_label=train_label) is None:
        raise RuntimeError(f"{name} finished without cached embeddings.")


def run_stream(body: dict, send):
    """Run with progress updates. ``send(text)`` pushes an SSE line."""
    global _run_gen
    _run_gen += 1
    gen = _run_gen
    mode = str(body.get("mode", "")).strip().lower()
    layout = str(body.get("layout", "")).strip().lower()
    color = str(body.get("color", "y16")).strip()
    try:
        pretrained, image, y = normalize(body.get("pretrained", ""), body.get("image", "none"), body.get("y", "none"))
        train_label = label_column(body.get("train_label", "y16"))
    except ValueError as exc:
        send(json.dumps({"error": str(exc)}))
        return
    if mode not in MODES or layout not in LAYOUTS:
        send(json.dumps({"error": "unknown image mode or layout"}))
        return
    if color not in COLUMNS:
        send(json.dumps({"error": "unknown color"}))
        return
    try:
        top_k_eval = _parse_top_k(body.get("top_k_eval", 3))
    except ValueError as exc:
        send(json.dumps({"error": str(exc)}))
        return
    def stale():
        return _run_gen != gen

    try:
        _ensure_cached(pretrained, image, y, mode, train_label, color, top_k_eval, send)
    except Exception as exc:
        send(json.dumps({"error": str(exc)}))
        return
    if stale():
        return

    send(json.dumps({"progress": "Loading embeddings."}))
    df = cases(mode)
    if color not in df.columns:
        send(json.dumps({"error": "unknown color"}))
        return
    encoded = load_combo(df, pretrained, image, y, train_label=train_label)
    if encoded is None:
        send(json.dumps({"error": f"{label_of(pretrained, image, y)} · {mode} is still being written. Try again when that file is finished."}))
        return
    full_df, full_encoded = df, encoded

    cp = locate(pretrained, image, y, mode, train_label=train_label)
    mtime = cp.stat().st_mtime if hasattr(cp, "stat") else 0
    shown_name = _display_name(pretrained, image, y, train_label)
    key = (shown_name, train_label, mode, layout, len(df), mtime, SEED)
    if key in _layouts:
        send(json.dumps({"progress": "Layout is cached."}))
        xy, idx, dist = _layouts[key]
    else:
        send(json.dumps({"progress": f"Finding {K} nearest neighbors for {len(df)} images."}))
        idx, dist = knn(encoded, K)
        if stale():
            return
        send(json.dumps({"progress": f"Computing {layout} layout for {len(df)} images. This can take a minute."}))
        xy = project(encoded, layout, seed=SEED, k=K, idx=idx, dist=dist)
        if stale():
            return
        _layouts[key] = (xy, idx, dist)

    if stale():
        return
    send(json.dumps({"progress": "Building the plot."}))
    colors_arr, legend = _paint(df[color].astype(str))
    figure, marker = _figure(
        df, xy, idx, colors_arr, layout == "knn",
        title=f"{shown_name} · {mode} · {layout}",
        color_name=color,
    )
    boxes = _load_boxes(pretrained, image, y, train_label)
    _thumbs.clear()  # clear cached thumbnails when switching encoder
    _view.update(df=df, idx=idx, dist=dist, marker=marker, color=color,
                 encoded=encoded, xy=np.asarray(xy, dtype=np.float64),
                 encoder_name=model_name(pretrained, y, label_col=train_label),
                 pretrained=pretrained, image_edit=image, y_edit=y,
                 train_label=train_label, layout=layout, label=shown_name,
                 boxes=boxes,
                 full_df=full_df, full_encoded=full_encoded, mode=mode)
    status = _status_text(shown_name, mode, layout, df, idx, color)
    send(json.dumps({"progress": "Scoring retrieval on the cached embeddings."}))
    baseline, baseline_name = _baseline(full_df, pretrained, image, y)
    metrics = _retrieval_table(
        shown_name, mode, full_df, full_encoded,
        top_k_eval=top_k_eval, baseline=baseline, baseline_name=baseline_name,
        eval_col=color,
    )
    dx_table = _dx_distribution(full_df, color)
    send(json.dumps({
        "done": True,
        "status": status,
        "metrics": metrics,
        "dx_table": dx_table,
        "figure": json.loads(pio.to_json(figure)),
        "marker": marker,
        "legend": _legend_html(legend),
        "colors": colors_arr,
        "neighbors": np.asarray(idx, dtype=int).tolist(),
        "xy": np.asarray(xy, dtype=float).tolist(),
        "base": _BASE,
        "near": _NEAR,
        "focus": _FOCUS,
    }))


def _display_name(pretrained: str, image: str, y: str, train_label: str) -> str:
    """Plot title. A Y edit shows its train grain, including y16."""
    name = label_of(pretrained, image, y)
    if y not in (None, "none"):
        return f"{name} · {train_label}"
    return name


def _rates(df, idx, column: str) -> tuple[float, float]:
    import pandas as pd

    labels = df[column].astype(str).to_numpy()
    matched = labels[idx] == labels[:, None]
    n = len(df)
    counts = pd.Series(labels).value_counts().to_numpy()
    chance = float(np.sum((counts / n) ** 2)) if n else 0.0
    rate = float(matched.mean()) if n else 0.0
    return rate, chance


def _status_text(shown_name, mode, layout, df, idx, color: str) -> str:
    rate, chance = _rates(df, idx, color)
    if color == "y16":
        match = f"Neighbor diagnosis match {rate:.2f} (chance {chance:.2f})."
    else:
        match = f"Neighbor {COLUMNS.get(color, color)} match {rate:.2f} (chance {chance:.2f})."
    skin = ""
    if color != "x_skintype" and "x_skintype" in df.columns:
        skin_rate, skin_chance = _rates(df, idx, "x_skintype")
        skin = f" Skin type match {skin_rate:.2f} (chance {skin_chance:.2f})."
    return (
        f"{shown_name} · {mode} · {layout} · {len(df)} images. "
        f"{match}{skin} "
        "Hover enlarges a dot and its neighbors. Click a dot to pin its thumbnails."
    )


def _dx_distribution(df, column: str):
    """Color-column × split count table for the right panel."""
    if column not in df.columns:
        return None
    try:
        from edit_encoder.edit.shared.split import get_split
    except Exception:
        return None
    labels = df[column].astype(str)
    ids = df["case_id"].astype(str)
    split = get_split()
    splits = ["train", "val", "test"]
    masks = {}
    for part in splits:
        masks[part] = ids.isin(set(split[part])).to_numpy()
    # Same order as the plot colors: most common value first.
    all_dx = rank_labels(labels.tolist())
    rows = []
    for dx in all_dx:
        is_dx = (labels == dx).to_numpy()
        counts = [int(is_dx[masks[s]].sum()) for s in splits]
        if any(c > 0 for c in counts):
            rows.append({"name": dx, "counts": counts})
    totals = [int(masks[s].sum()) for s in splits]
    caption = "  ".join(f"{s} {t}" for s, t in zip(splits, totals))
    return {
        "caption": caption,
        "splits": splits,
        "rows": rows,
        "header": COLUMNS.get(column, column),
    }


_METRIC_KS = (1, 5, 10)


def _parse_top_k(value) -> int | None:
    """``top_k_eval`` from the interface. Empty or 0 scores every diagnosis."""
    if value is None:
        return 3
    text = str(value).strip()
    if text == "":
        return None
    if not text.isdigit():
        raise ValueError("top K eval must be empty or a whole number")
    count = int(text)
    return None if count < 1 else count


def _baseline(df, pretrained: str, image: str, y: str):
    """Raw pretrained embeddings, when the selected combo is an edit of them."""
    if image == "none" and y == "none":
        return None, None
    return load_combo(df, pretrained, "none", "none"), pretrained


def _retrieval_table(
    encoder: str,
    mode: str,
    df,
    encoded,
    *,
    top_k_eval: int | None = 3,
    baseline=None,
    baseline_name: str | None = None,
    eval_col: str = "y16",
):
    """Before/after retrieval tables from cached embeddings.

    ``eval_col`` is the color partition. ``top_k_eval`` keeps its most
    common known values. The same classes are scored for the pretrained
    encoder and the edited one. Layout is two columns, before then after:
    top row is the top-K subset, bottom row is every known class.
    """
    if mode != "dscope" or eval_col not in df.columns:
        return None
    try:
        from edit_encoder.eval.retrieval import retrieval_metrics
        from edit_encoder.edit.shared.split import get_split
    except Exception:
        return None
    labels = df[eval_col].astype(str).to_numpy()
    known = known_mask(labels)
    ids = df["case_id"].astype(str)
    split = get_split()
    columns = [item for k in _METRIC_KS for item in (f"P@{k}", f"R@{k}")] + ["MAP@R"]

    def _split_masks(mask_base):
        masks = {}
        for part in ("train", "val", "test"):
            m = mask_base & ids.isin(set(split[part])).to_numpy()
            if int(m.sum()) > 1:
                masks[part] = m
        return masks

    def _score_all(emb, lbl, mask_base, caption):
        """Score all + per-split, return a table dict."""
        rows = {}
        if int(mask_base.sum()) > 1:
            rows["all"] = retrieval_metrics(emb[mask_base], lbl[mask_base], _METRIC_KS)
        for part, m in _split_masks(mask_base).items():
            rows[part] = retrieval_metrics(emb[m], lbl[m], _METRIC_KS)
        if not rows:
            return None
        order = [n for n in ("all", "train", "val", "test") if n in rows]
        return {
            "caption": caption,
            "columns": columns,
            "rows": [
                {"name": n, "values": [rows[n].get(c, {}).get("macro") for c in columns]}
                for n in order
            ],
        }

    base = baseline_name if baseline is not None else None
    base_encoded = baseline

    import pandas as pd
    counts = pd.Series(labels[known]).value_counts()
    topk_names = None
    if top_k_eval is not None and len(counts):
        topk_names = counts.index[: int(top_k_eval)].astype(str).tolist()

    # Grid layout: columns = [all, top-K], rows = [pretrained, edited]
    # Each cell is a table dict or None.
    # pairs mark which cells to bold-compare (same column, row 0 vs row 1).
    has_base = base_encoded is not None

    in_topk = None
    if topk_names:
        in_topk = np.isin(labels, topk_names)

    # row 1: pretrained (only when the selected encoder is not already a base)
    base_all = None
    base_topk = None
    if has_base:
        base_all = _score_all(base_encoded, labels, known, f"{base} (pretrained) · all")
        if in_topk is not None:
            base_topk = _score_all(base_encoded, labels, known & in_topk,
                                   f"{base} (pretrained) · top {len(topk_names)}")

    # row 2 (or row 1 for base encoders): the selected encoder
    cur_all = _score_all(encoded, labels, known, f"{encoder} · all")
    cur_topk = None
    if in_topk is not None:
        cur_topk = _score_all(encoded, labels, known & in_topk,
                              f"{encoder} · top {len(topk_names)}")

    # Assemble into a flat list; record (row, col) positions for the grid.
    # Grid has n_cols = 1 or 2 depending on whether top-K is requested.
    n_cols = 2 if topk_names else 1
    tables = []
    grid = {}  # slot -> index in tables

    def _add(table, slot):
        if table is None:
            return
        grid[slot] = len(tables)
        tables.append(table)

    if has_base:
        _add(base_all, (0, 0))
        if topk_names:
            _add(base_topk, (0, 1))
    _add(cur_all, (1 if has_base else 0, 0))
    if topk_names:
        _add(cur_topk, (1 if has_base else 0, 1))

    if not tables:
        return None

    # pairs: bold the better value in each column (pretrained vs edited)
    pairs = []
    for col in range(n_cols):
        r0 = (0, col)
        r1 = (1, col) if has_base else None
        if r1 and r0 in grid and r1 in grid:
            pairs.append([grid[r0], grid[r1]])

    n_rows = 2 if has_base else 1
    note = None
    if topk_names:
        pretty = "y16" if eval_col == "y16" else COLUMNS.get(eval_col, eval_col)
        note = f"Top {len(topk_names)} {pretty} by count: " + ", ".join(topk_names)
    return {"tables": tables, "pairs": pairs, "note": note, "n_cols": n_cols, "n_rows": n_rows}


def rescore(body) -> dict:
    """Recompute retrieval tables on the embeddings already loaded for the plot."""
    full_df = _view.get("full_df")
    full_encoded = _view.get("full_encoded")
    encoder = _view.get("label") or _view.get("encoder_name")
    mode = _view.get("mode")
    df = _view.get("df")
    idx = _view.get("idx")
    if full_df is None or full_encoded is None or encoder is None or df is None or idx is None:
        return {"error": "Run a view first."}
    if isinstance(body, dict):
        top_k_eval = body.get("top_k_eval", 3)
        color = str(body.get("color") or _view.get("color") or "y16").strip()
    else:
        top_k_eval = body
        color = str(_view.get("color") or "y16")
    if color not in COLUMNS or color not in full_df.columns:
        return {"error": "unknown color"}
    try:
        k = _parse_top_k(top_k_eval)
    except ValueError as exc:
        return {"error": str(exc)}
    _view["color"] = color
    baseline, baseline_name = _baseline(
        full_df,
        _view.get("pretrained") or "",
        _view.get("image_edit") or "none",
        _view.get("y_edit") or "none",
    )
    metrics = _retrieval_table(
        encoder, mode, full_df, full_encoded,
        top_k_eval=k, baseline=baseline, baseline_name=baseline_name,
        eval_col=color,
    )
    dx_table = _dx_distribution(full_df, color)
    shown = _view.get("label") or encoder
    status = _status_text(shown, mode, _view.get("layout") or "", df, idx, color)
    status += " The plot layout is unchanged."
    if metrics is None:
        return {
            "error": "Retrieval scores are only available for dermoscopy embeddings.",
            "dx_table": dx_table,
            "status": status,
        }
    return {"metrics": metrics, "dx_table": dx_table, "status": status}


def recolor(name: str):
    df = _view["df"]
    if df is None:
        return {"error": "run a view first"}
    if name not in COLUMNS:
        return {"error": "unknown color"}
    colors, legend = _paint(df[name].astype(str))
    _view["color"] = name
    return {
        "colors": colors,
        "legend": _legend_html(legend),
        "marker": _view["marker"],
        "texts": _hover_texts(df, name),
    }


def _legend_html(items):
    import html as html_lib
    if not items:
        return (
            "<span style='color:#666;font:12px sans-serif'>"
            "Too many levels to list. Hover a point to read its label.</span>"
        )
    spans = "".join(
        "<span style='margin-right:12px;white-space:nowrap'>"
        f"<i style='background:{color};width:9px;height:9px;display:inline-block;"
        "border-radius:2px;margin-right:4px'></i>"
        f"{html_lib.escape(name)}</span>"
        for color, name in items
    )
    return f"<div style='font:12px sans-serif;line-height:1.7'>{spans}</div>"


def click(i: int):
    df = _view["df"]
    if df is None or i < 0 or i >= len(df):
        return {"cards": []}
    row = df.iloc[i]
    cards = [{"src": f"/thumb/{i}", "caption": _caption(row)}]
    for neighbor, distance in zip(_view["idx"][i], _view["dist"][i]):
        other = df.iloc[int(neighbor)]
        cards.append({
            "src": f"/thumb/{int(neighbor)}",
            "caption": f"{float(distance):.1f} · {_caption(other)}{_marks(row, other, _view.get('color') or 'y16')}",
        })
    return {"cards": cards}


def _caption(row) -> str:
    import html
    color = _view.get("color") or "y16"
    lines = [f"<b>{html.escape(str(row.case_id))}</b>"]
    if color in getattr(row, "index", []):
        lines.append(html.escape(str(row[color])))
    if color != "y16" and "y16" in getattr(row, "index", []):
        lines.append(html.escape(str(row.y16)))
    skin = html.escape(str(row.x_skintype)) if "x_skintype" in getattr(row, "index", []) else ""
    site = html.escape(str(row.x_location)) if "x_location" in getattr(row, "index", []) else ""
    lines.append(f"{skin} · {site}")
    return "<br>".join(lines)


def _fullimg(i: int) -> bytes:
    """JPEG of the same short-edge resize the encoder receives, with box overlay if available."""
    df = _view["df"]
    path = str(df.iloc[i]["path"])
    case_id = str(df.iloc[i]["case_id"])
    image = load_rgb(path)
    boxes = _view.get("boxes")
    if boxes and case_id in boxes:
        image = _draw_box_on_image(image, boxes[case_id])
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    image.close()
    return buffer.getvalue()


def _get_encoder(name: str):
    """Lazy-load and cache an encoder model on GPU.

    Only one encoder is kept in memory at a time — switching to a different
    encoder evicts the previous one so GPU memory does not accumulate.
    """
    if name in _encoder_cache:
        return _encoder_cache[name]
    import torch, gc
    # Evict all previously cached encoders to free GPU memory.
    for old_name in list(_encoder_cache):
        del _encoder_cache[old_name]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    from edit_vlm.reasonedit.encoders import get_image_encoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[reembed] loading {name} on {device}", flush=True)
    model = get_image_encoder(name, device=device)
    _encoder_cache[name] = model
    return model


def apply_spurious(body: dict):
    """Draw selected artifacts on the original image and return a JPEG.

    The UI sends a dict of slider/toggle values. This function builds a
    ``ComposeConfig`` with gates set to 0 or 1 and specific parameter values,
    then calls ``compose`` once. The original file is the source every time.
    """
    df = _view.get("df")
    if df is None:
        return None, "Run a view first."
    try:
        index = int(body.get("index", -1))
        seed = int(body.get("seed", 0))
    except (TypeError, ValueError):
        return None, "bad index or seed"
    if index < 0 or index >= len(df):
        return None, "bad index"
    artifacts = body.get("artifacts") or {}
    if not isinstance(artifacts, dict):
        return None, "bad artifacts"
    from edit_image import ComposeConfig, Editor

    image = load_rgb(str(df.iloc[index]["path"]))
    try:
        editor = Editor(str(body.get("editor") or "manual"), seed=seed)
    except ValueError as exc:
        image.close()
        return None, str(exc)
    try:
        hair_spec = artifacts.get("hair")
        if isinstance(hair_spec, dict):
            hair_density = hair_spec.get("density", "none")
        else:
            hair_density = str(hair_spec) if hair_spec else "none"
        hair_on = hair_density.strip().lower() not in ("", "none", "off")

        temp_spec = artifacts.get("temperature")
        if isinstance(temp_spec, dict):
            delta = float(temp_spec.get("delta", 0))
        else:
            delta = float(temp_spec) if temp_spec else 0.0
        temp_on = abs(delta) > 1e-6

        config = ComposeConfig(
            p_black_background=1.0 if artifacts.get("black_background") else 0.0,
            p_temperature=1.0 if temp_on else 0.0,
            temperature_low=delta, temperature_high=delta,
            p_dscope_border=1.0 if artifacts.get("dscope_border") else 0.0,
            p_hair=1.0 if hair_on else 0.0,
            hair_densities=(hair_density,) if hair_on else ("none",),
            p_purple_ink=1.0 if artifacts.get("purple_ink") else 0.0,
            p_ruler=1.0 if artifacts.get("ruler") else 0.0,
            p_crop=0.0,
            p_augment=1.0 if artifacts.get("augment") else 0.0,
            augment_strength="strong",
        )
        edited, _ = editor.compose(image, seed=seed, config=config)
    except ValueError as exc:
        image.close()
        return None, str(exc)
    buffer = io.BytesIO()
    edited.save(buffer, format="JPEG", quality=90)
    edited.close()
    image.close()
    return buffer.getvalue(), None


def reembed(jpeg_bytes: bytes) -> dict:
    """Encode an edited image and find its position among the existing points."""
    encoded = _view.get("encoded")
    xy = _view.get("xy")
    encoder_name = _view.get("encoder_name")
    df = _view.get("df")
    if encoded is None or xy is None or encoder_name is None or df is None:
        return {"error": "Run a view first."}

    pil = load_rgb(Image.open(io.BytesIO(jpeg_bytes)))
    model = _get_encoder(encoder_name)
    import torch
    with torch.no_grad():
        vec = model.encode([pil]).detach().cpu().numpy().astype(np.float32)[0]
    pil.close()

    # L2 distances to every existing point
    diffs = encoded - vec[None, :]
    dists = np.sqrt((diffs ** 2).sum(axis=1))
    nn_idx = np.argsort(dists)[:K]
    nn_dist = dists[nn_idx]

    # Project into 2D: weighted centroid of k nearest neighbors
    weights = 1.0 / (nn_dist + 1e-8)
    weights /= weights.sum()
    new_xy = (weights[:, None] * xy[nn_idx]).sum(axis=0).tolist()

    # Original point index
    orig_idx = int(np.argmin(dists))
    orig_xy = xy[orig_idx].tolist()
    l2_shift = float(np.linalg.norm(vec - encoded[orig_idx]))

    orig_row = df.iloc[orig_idx]
    cards = []
    for j, d in zip(nn_idx.tolist(), nn_dist.tolist()):
        row = df.iloc[j]
        mark = _marks(orig_row, row, _view.get("color") or "y16")
        cards.append({
            "src": f"/thumb/{j}",
            "caption": f"{d:.1f} · {_caption(row)}{mark}",
        })

    return {
        "new_xy": new_xy,
        "orig_xy": orig_xy,
        "orig_idx": orig_idx,
        "l2_shift": round(l2_shift, 2),
        "neighbors": nn_idx.tolist(),
        "cards": cards,
    }


def _load_boxes(pretrained: str, image: str, y: str, train_label: str = "y16") -> dict | None:
    """Load bounding boxes for an image editor, or None."""
    csv = boxes_path(pretrained, image, y, train_label=train_label)
    if csv is None:
        return None
    import pandas as pd
    try:
        table = pd.read_csv(csv)
        if not {"case_id", "x", "y", "w", "h", "thumb_w", "thumb_h", "ok"}.issubset(table.columns):
            return None
        boxes = {}
        for row in table.itertuples(index=False):
            if int(row.ok) == 1:
                boxes[str(row.case_id)] = (int(row.x), int(row.y), int(row.w), int(row.h),
                                           int(row.thumb_w), int(row.thumb_h))
        return boxes if boxes else None
    except Exception:
        return None


def _draw_box_on_image(image: Image.Image, box: tuple) -> Image.Image:
    """Draw a green bounding box, rescaled from detection thumbnail coords to the displayed size."""
    from PIL import ImageDraw
    bx, by, bw, bh, tw, th = box
    iw, ih = image.size
    sx, sy = iw / tw, ih / th
    rx, ry = int(bx * sx), int(by * sy)
    rw, rh = int(bw * sx), int(bh * sy)
    draw = ImageDraw.Draw(image)
    lw = max(2, min(iw, ih) // 80)
    draw.rectangle([rx, ry, rx + rw, ry + rh], outline="#00ff00", width=lw)
    return image


def _jpeg(i: int) -> bytes:
    df = _view["df"]
    path = str(df.iloc[i]["path"])
    case_id = str(df.iloc[i]["case_id"])
    boxes = _view.get("boxes")
    cache_key = (path, _view.get("encoder_name"))
    cached = _thumbs.get(cache_key)
    if cached is None:
        image = load_rgb(path)
        image.thumbnail((256, 256))
        if boxes and case_id in boxes:
            image = _draw_box_on_image(image, boxes[case_id])
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        image.close()
        cached = buffer.getvalue()
        _thumbs[cache_key] = cached
    return cached


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path)
        if path.path == "/":
            self._bytes(INDEX.read_bytes(), "text/html; charset=utf-8")
        elif path.path == "/plotly.js":
            self._bytes(_PLOTLY_BYTES, "application/javascript")
        elif path.path == "/api/meta":
            self._json(_meta())
        elif path.path == "/api/color":
            name = parse_qs(path.query).get("name", ["y16"])[0]
            self._json(recolor(name))
        elif path.path == "/api/click":
            try:
                i = int(parse_qs(path.query).get("i", ["-1"])[0])
            except ValueError:
                i = -1
            self._json(click(i))
        elif path.path == "/api/fullimg":
            try:
                i = int(parse_qs(path.query).get("i", ["-1"])[0])
            except ValueError:
                i = -1
            df = _view.get("df")
            if df is None or i < 0 or i >= len(df):
                self.send_error(404)
            else:
                self._bytes(_fullimg(i), "image/jpeg")
        elif path.path.startswith("/thumb/"):
            self._thumb(path.path)
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlparse(self.path).path
        if url == "/api/apply_spurious":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "could not read the request"})
                return
            jpeg, err = apply_spurious(body)
            if err:
                self._json({"error": err})
                return
            self._bytes(jpeg, "image/jpeg")
            return
        if url == "/api/reembed":
            length = int(self.headers.get("Content-Length", "0"))
            jpeg_bytes = self.rfile.read(length)
            result = reembed(jpeg_bytes)
            self._json(result)
            return
        if url == "/api/rescore":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "could not read the request"})
                return
            self._json(rescore(body))
            return
        if url != "/api/run":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "could not read the request"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(line):
            self.wfile.write(f"data: {line}\n\n".encode())
            self.wfile.flush()

        run_stream(body, send)

    def log_message(self, fmt, *args):
        return

    def _thumb(self, path: str):
        try:
            i = int(path.removeprefix("/thumb/"))
        except ValueError:
            self.send_error(404)
            return
        df = _view["df"]
        if df is None or i < 0 or i >= len(df):
            self.send_error(404)
            return
        self._bytes(_jpeg(i), "image/jpeg")

    def _json(self, payload):
        self._bytes(json.dumps(payload).encode(), "application/json")

    def _bytes(self, payload: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    main()
