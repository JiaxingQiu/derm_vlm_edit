"""Local page for the cached embedding plots.

Reads ``viz/.cache`` only. A combo that is still being encoded is reported
and left alone.

    python /scratch/jq2uw/MME/derm_vlm_edit/viz/interface/app.py

Then open http://127.0.0.1:7860 . From a laptop, forward that port first.
"""

from __future__ import annotations

import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import plotly.io as pio
from PIL import Image

HERE = Path(__file__).resolve().parent
VIZ = HERE.parent
REPO = VIZ.parent
sys.path.insert(0, str(VIZ))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from reasonedit.encoders.images import load_rgb  # noqa: E402
from utils.cases import MODES, cases  # noqa: E402
from utils.embed import encoder_names, load  # noqa: E402
from utils.geom import LAYOUTS, knn, project, purity  # noqa: E402
from utils.paths import CACHE, REPO as PATH_REPO  # noqa: E402
from utils.plot import COLUMNS, _BASE, _FOCUS, _NEAR, _figure, _marks, _paint  # noqa: E402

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
}
_layouts: dict = {}
_thumbs: dict = {}
_run_gen = 0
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


def _cached_path(encoder: str, mode: str):
    path = CACHE / f"{encoder}_{mode}.npz"
    if path.exists():
        return path
    legacy = PATH_REPO / "viz" / "cache" / f"{encoder}_{mode}.npz"
    if legacy.exists():
        return legacy
    try:
        from edit_encoder.shared.cache import load_embeddings
        if load_embeddings(encoder, mode) is not None:
            return f"edit_encoder_cache:{encoder}:{mode}"
    except Exception:
        pass
    return None


def _inventory():
    ready, waiting = [], []
    for encoder in encoder_names():
        for mode in MODES:
            item = {"encoder": encoder, "mode": mode}
            (ready if _cached_path(encoder, mode) else waiting).append(item)
    return ready, waiting


def _meta():
    ready, waiting = _inventory()
    return {
        "encoders": list(encoder_names()),
        "modes": list(MODES),
        "layouts": list(LAYOUTS),
        "columns": COLUMNS,
        "ready": ready,
        "waiting": waiting,
    }


def _count(text, n_max):
    text = str(text or "").strip()
    if not text:
        return None
    if not text.isdigit():
        raise ValueError("downsample must be empty or a whole number")
    count = int(text)
    if count < 2:
        raise ValueError("downsample must be at least 2")
    return min(count, n_max)


def _subset(df, encoded, count):
    if count is None or count >= len(df):
        return df.reset_index(drop=True), encoded
    take = np.sort(np.random.default_rng(SEED).choice(len(df), size=count, replace=False))
    return df.iloc[take].reset_index(drop=True), encoded[take]


def run_stream(body: dict, send):
    """Run with progress updates. ``send(text)`` pushes an SSE line."""
    global _run_gen
    _run_gen += 1
    gen = _run_gen
    encoder = str(body.get("encoder", "")).strip().lower()
    mode = str(body.get("mode", "")).strip().lower()
    layout = str(body.get("layout", "")).strip().lower()
    color = str(body.get("color", "y16")).strip()
    if encoder not in encoder_names() or mode not in MODES or layout not in LAYOUTS:
        send(json.dumps({"error": "unknown encoder, image mode, or layout"}))
        return
    if color not in COLUMNS:
        send(json.dumps({"error": "unknown color"}))
        return
    if _cached_path(encoder, mode) is None:
        _, waiting = _inventory()
        waiting_text = ", ".join(f"{item['encoder']} {item['mode']}" for item in waiting)
        send(json.dumps({"error": f"{encoder} {mode} is not in the cache yet. Still encoding: {waiting_text}."}))
        return

    def stale():
        return _run_gen != gen

    send(json.dumps({"progress": "Loading embeddings."}))
    df = cases(mode)
    encoded = load(df, encoder)
    if encoded is None:
        send(json.dumps({"error": f"{encoder} {mode} is still being written. Try again when that file is finished."}))
        return
    try:
        count = _count(body.get("downsample"), len(df))
    except ValueError as exc:
        send(json.dumps({"error": str(exc)}))
        return
    full_df, full_encoded = df, encoded
    df, encoded = _subset(df, encoded, count)

    cp = _cached_path(encoder, mode)
    mtime = cp.stat().st_mtime if hasattr(cp, "stat") else 0
    key = (encoder, mode, layout, len(df), mtime, SEED)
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
        title=f"{encoder} · {mode} · {layout}",
    )
    _view.update(df=df, idx=idx, dist=dist, marker=marker, color=color,
                 encoded=encoded, xy=np.asarray(xy, dtype=np.float64),
                 encoder_name=encoder)
    table = purity(df, idx).set_index("attribute")
    diagnosis = table.loc["y16"]
    skin = table.loc["x_skintype"]
    shown = "all" if count is None else str(len(df))
    status = (
        f"{encoder} · {mode} · {layout} · {shown} of the images. "
        f"Neighbor diagnosis match {diagnosis.neighbor_match:.2f} "
        f"(chance {diagnosis.chance:.2f}). "
        f"Skin type match {skin.neighbor_match:.2f} (chance {skin.chance:.2f}). "
        "Hover enlarges a dot and its neighbors. Click a dot to pin its thumbnails."
    )
    send(json.dumps({"progress": "Scoring retrieval on the cached embeddings."}))
    metrics = _retrieval_table(encoder, mode, full_df, full_encoded)
    dx_table = _dx_distribution(full_df, mode)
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


def _dx_distribution(df, mode: str):
    """Diagnosis × split count table for the right panel."""
    if "y16" not in df.columns:
        return None
    try:
        from edit_encoder.shared.split import get_split
    except Exception:
        return None
    labels = df["y16"].astype(str)
    ids = df["case_id"].astype(str)
    split = get_split()
    splits = ["train", "val", "test"]
    masks = {}
    for part in splits:
        masks[part] = ids.isin(set(split[part])).to_numpy()
    # count per diagnosis per split, ordered by total descending
    all_dx = labels.value_counts().index.tolist()
    rows = []
    for dx in all_dx:
        is_dx = (labels == dx).to_numpy()
        counts = [int(is_dx[masks[s]].sum()) for s in splits]
        rows.append({"name": dx, "counts": counts})
    totals = [int(masks[s].sum()) for s in splits]
    caption = "  ".join(f"{s} {t}" for s, t in zip(splits, totals))
    return {"caption": caption, "splits": splits, "rows": rows}


_METRIC_KS = (1, 5, 10)
_BASE_ENCODERS = ("panderm", "dinov2", "biomedclip")


def _retrieval_table(encoder: str, mode: str, df, encoded):
    """Retrieval tables for the plotted encoder.

    Returns ``{"tables": [...]}``.  For edited encoders that have a base,
    the pretrained base table is on the left.  When a learn_y cache has
    ``top_k`` in meta.json, an extra top-k–only table is included so the
    numbers match what the notebook prints.
    """
    if mode != "dscope" or "y16" not in df.columns:
        return None
    try:
        from edit_encoder.shared.eval import retrieval_metrics
        from edit_encoder.shared.split import get_split
    except Exception:
        return None
    labels = df["y16"].astype(str).to_numpy()
    known = np.array([label.lower() != "unknown" for label in labels])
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

    is_base = encoder in _BASE_ENCODERS
    base = None if is_base else next(
        (name for name in _BASE_ENCODERS if name in encoder), None
    )

    # read top_k from meta.json if available
    top_k = _read_top_k(encoder)
    topk_names = None
    if top_k is not None:
        import pandas as pd
        counts = pd.Series(labels[known]).value_counts()
        topk_names = counts.index[:int(top_k)].tolist()

    # 2-col grid: top row = pretrained, bottom row = tuned.
    # Order: [base-topk, base-all, cur-topk, cur-all] so the grid fills
    # (0,0)=base-topk  (0,1)=base-all
    # (1,0)=cur-topk   (1,1)=cur-all
    # Bold pairs: (0,2) for topk and (1,3) for all.
    base_encoded = None
    if base is not None:
        from utils.embed import load as _load_embed
        base_encoded = _load_embed(df, base)

    base_tables = []
    cur_tables = []

    if topk_names is not None:
        in_topk = np.isin(labels, topk_names)
        if base_encoded is not None:
            t = _score_all(base_encoded, labels, known & in_topk,
                           f"{base} (pretrained) · top {top_k}")
            if t:
                base_tables.append(t)
        t = _score_all(encoded, labels, known & in_topk,
                       f"{encoder} · top {top_k}")
        if t:
            cur_tables.append(t)

    if base_encoded is not None:
        t = _score_all(base_encoded, labels, known, f"{base} (pretrained)")
        if t:
            base_tables.append(t)
    t = _score_all(encoded, labels, known, encoder)
    if t:
        cur_tables.append(t)

    tables = base_tables + cur_tables

    return {"tables": tables} if tables else None


def _read_top_k(encoder: str):
    """Read top_k from the cache meta.json, if it exists."""
    try:
        from edit_encoder.shared.cache import CACHE_ROOT
        import json as _json
        for direction in ("learn_y", "unlearn"):
            meta_path = CACHE_ROOT / direction / encoder / "meta.json"
            if meta_path.exists():
                meta = _json.loads(meta_path.read_text())
                tk = meta.get("top_k")
                if tk is not None:
                    return int(tk)
    except Exception:
        pass
    return None


def recolor(name: str):
    df = _view["df"]
    if df is None:
        return {"error": "run a view first"}
    if name not in COLUMNS:
        return {"error": "unknown color"}
    colors, legend = _paint(df[name].astype(str))
    _view["color"] = name
    return {"colors": colors, "legend": _legend_html(legend), "marker": _view["marker"]}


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
            "caption": f"{float(distance):.1f} · {_caption(other)}{_marks(row, other)}",
        })
    return {"cards": cards}


def _caption(row) -> str:
    import html
    return (
        f"<b>{html.escape(str(row.case_id))}</b><br>{html.escape(str(row.y16))}"
        f"<br>{html.escape(str(row.x_skintype))} · {html.escape(str(row.x_location))}"
    )


def _fullimg(i: int) -> bytes:
    """JPEG of the same short-edge resize the encoder receives."""
    path = str(_view["df"].iloc[i]["path"])
    image = load_rgb(path)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    image.close()
    return buffer.getvalue()


def _get_encoder(name: str):
    """Lazy-load and cache an encoder model on GPU."""
    if name in _encoder_cache:
        return _encoder_cache[name]
    import torch
    from reasonedit.encoders import get_image_encoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[reembed] loading {name} on {device}", flush=True)
    model = get_image_encoder(name, device=device)
    _encoder_cache[name] = model
    return model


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

    # Neighbor cards (compare against the original point for same-diagnosis labels)
    import html as html_lib
    orig_row = df.iloc[orig_idx]
    cards = []
    for j, d in zip(nn_idx.tolist(), nn_dist.tolist()):
        row = df.iloc[j]
        mark = _marks(orig_row, row)
        cards.append({
            "src": f"/thumb/{j}",
            "caption": (
                f"{d:.1f} · <b>{html_lib.escape(str(row.case_id))}</b>"
                f"<br>{html_lib.escape(str(row.y16))}"
                f"<br>{html_lib.escape(str(row.x_skintype))} · {html_lib.escape(str(row.x_location))}"
                f"{mark}"
            ),
        })

    return {
        "new_xy": new_xy,
        "orig_xy": orig_xy,
        "orig_idx": orig_idx,
        "l2_shift": round(l2_shift, 2),
        "neighbors": nn_idx.tolist(),
        "cards": cards,
    }


def _jpeg(i: int) -> bytes:
    path = str(_view["df"].iloc[i]["path"])
    cached = _thumbs.get(path)
    if cached is None:
        image = load_rgb(path)
        image.thumbnail((256, 256))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        image.close()
        cached = buffer.getvalue()
        _thumbs[path] = cached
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
        if url == "/api/reembed":
            length = int(self.headers.get("Content-Length", "0"))
            jpeg_bytes = self.rfile.read(length)
            result = reembed(jpeg_bytes)
            self._json(result)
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
