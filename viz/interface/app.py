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

from utils.cases import MODES, cases  # noqa: E402
from utils.embed import ENCODERS, load  # noqa: E402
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
}
_layouts: dict = {}
_thumbs: dict = {}
_run_gen = 0


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Embedding interface at http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


def _cached_path(encoder: str, mode: str):
    path = CACHE / f"{encoder}_{mode}.npz"
    if path.exists():
        return path
    legacy = PATH_REPO / "viz" / "cache" / f"{encoder}_{mode}.npz"
    if legacy.exists():
        return legacy
    return None


def _inventory():
    ready, waiting = [], []
    for encoder in ENCODERS:
        for mode in MODES:
            item = {"encoder": encoder, "mode": mode}
            (ready if _cached_path(encoder, mode) else waiting).append(item)
    return ready, waiting


def _meta():
    ready, waiting = _inventory()
    return {
        "encoders": list(ENCODERS),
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
    if encoder not in ENCODERS or mode not in MODES or layout not in LAYOUTS:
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
    df, encoded = _subset(df, encoded, count)

    key = (encoder, mode, layout, len(df), _cached_path(encoder, mode).stat().st_mtime, SEED)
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
    _view.update(df=df, idx=idx, dist=dist, marker=marker, color=color)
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
    send(json.dumps({
        "done": True,
        "status": status,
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


def _jpeg(i: int) -> bytes:
    path = str(_view["df"].iloc[i]["path"])
    cached = _thumbs.get(path)
    if cached is None:
        image = Image.open(path).convert("RGB")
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
        elif path.path.startswith("/thumb/"):
            self._thumb(path.path)
        else:
            self.send_error(404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/run":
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
