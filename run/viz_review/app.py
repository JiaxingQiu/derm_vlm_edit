#!/usr/bin/env python3
"""Human-edit visualization interface.

Explore annotator correction behavior over time: arrow timeline of label
transitions, confusion heatmap, cumulative composition, and edit rate.

    python app.py
    python app.py --port 7861

Then open http://127.0.0.1:7861 .  From a laptop, forward that port first.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import data as D
import plots as P

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.27.0.min.js"

# ── HTML page ────────────────────────────────────────────────────────────

INDEX_HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Human Edit Explorer</title>
<script src="PLOTLY_SRC"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         color: #333; background: #fafafa; }
  #controls { display: flex; gap: 16px; align-items: center; padding: 12px 20px;
              background: #fff; border-bottom: 1px solid #ddd; flex-wrap: wrap; }
  #controls label { font-weight: 600; font-size: 13px; }
  #controls select { font-size: 13px; padding: 4px 8px; }
  #status { padding: 8px 20px; font-size: 13px; color: #666; min-height: 28px; }
  .plot-box { background: #fff; border: 1px solid #eee; border-radius: 6px;
              margin: 10px 20px; padding: 8px; }
  .summary { padding: 10px 20px; font-size: 13px; color: #444; }
  .summary b { color: #111; }
  #hover-info { position: fixed; z-index: 9999;
               background: #fff; border: 1px solid #aaa; border-radius: 6px;
               padding: 8px 10px; box-shadow: 0 2px 10px rgba(0,0,0,.3);
               display: none; font-size: 12px; line-height: 1.4; max-width: 340px; }
  #hover-info:not(.pinned) { pointer-events: none; }
  #hover-info img { display: block; margin-bottom: 6px; border-radius: 3px;
                    max-width: 180px; max-height: 180px; }
  #hover-info .info-text b { color: #111; }
</style>
</head>
<body>
<div id="controls">
  <div><label>Annotator</label><br><select id="annotator"></select></div>
  <div><label>VLM</label><br><select id="model"></select></div>
  <div><label>Dx Granularity</label><br><select id="resolution"></select></div>
  <div><label>Color by</label><br>
    <select id="colorby">
      <option value="human_label">Corrected (ending)</option>
      <option value="model_label">Model (starting)</option>
    </select>
  </div>
  <div><label>Biopsy Diagnosis</label><br>
    <select id="showgt">
      <option value="off">Hide</option>
      <option value="on">Show</option>
    </select>
  </div>

</div>
<div id="status"></div>
<div class="summary" id="summary"></div>
<div class="plot-box"><div id="rank1" style="width:100%"></div></div>
<div class="plot-box"><div id="rank2" style="width:100%"></div></div>
<div class="plot-box"><div id="rank3" style="width:100%"></div></div>
<div class="plot-box"><div id="time" style="width:100%"></div></div>
<div id="hover-info"><img id="hover-img"><div class="info-text" id="hover-text"></div></div>
<script>
const $ = id => document.getElementById(id);

async function loadPlot() {
  const params = {
    annotator: $('annotator').value,
    model: $('model').value,
    resolution: $('resolution').value,
    color_by: $('colorby').value,
    show_gt: $('showgt').value,
  };
  if (!params.annotator || !params.model) return;
  $('status').textContent = 'Loading...';
  try {
    const resp = await fetch('/api/load', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(params),
    });
    const data = await resp.json();
    if (data.error) { $('status').textContent = data.error; return; }
    $('status').textContent = data.status;
    $('summary').innerHTML = data.summary_html;
    window._thumbs = data.thumbs || {};
    for (const k of ['rank1','rank2','rank3','time']) {
      Plotly.react(k, data[k].data, data[k].layout, {responsive: true});
    }
    attachThumbHover();
  } catch(e) {
    $('status').textContent = 'Error: ' + e.message;
  }
}

function attachThumbHover() {
  const box = $('hover-info'), img = $('hover-img'), txt = $('hover-text');
  let justPinned = 0;
  function showBox(pt, ev) {
    const [html, caseId] = pt.customdata;
    const b64 = caseId && (window._thumbs || {})[caseId];
    img.style.display = b64 ? 'block' : 'none';
    if (b64) img.src = 'data:image/jpeg;base64,' + b64;
    txt.innerHTML = html || '';
    box.style.display = 'block';
    const bx = box.getBoundingClientRect();
    let left = ev.clientX + 16;
    let top = ev.clientY - 40;
    if (left + bx.width > window.innerWidth - 8) left = ev.clientX - bx.width - 16;
    if (top + bx.height > window.innerHeight - 8) top = window.innerHeight - bx.height - 8;
    if (top < 4) top = 4;
    box.style.left = left + 'px';
    box.style.top = top + 'px';
  }
  for (const k of ['rank1','rank2','rank3']) {
    const el = $(k);
    el.on('plotly_hover', function(ev) {
      if (box.classList.contains('pinned')) return;
      const pt = ev.points && ev.points[0];
      if (!pt || !pt.customdata) { box.style.display = 'none'; return; }
      showBox(pt, ev.event);
    });
    el.on('plotly_unhover', function() {
      if (!box.classList.contains('pinned')) box.style.display = 'none';
    });
    el.on('plotly_click', function(ev) {
      const pt = ev.points && ev.points[0];
      if (!pt || !pt.customdata) return;
      showBox(pt, ev.event);
      box.classList.add('pinned');
      justPinned = Date.now();
    });
  }
  document.addEventListener('click', function(ev) {
    if (!box.classList.contains('pinned')) return;
    if (Date.now() - justPinned < 300) return;
    if (box.contains(ev.target)) return;
    box.classList.remove('pinned');
    box.style.display = 'none';
  });
}

async function init() {
  const resp = await fetch('/api/meta');
  const meta = await resp.json();
  const ann = $('annotator'), mod = $('model'), res = $('resolution');
  const names = meta.annotator_names || {};
  meta.annotators.forEach(a => { const o = new Option(names[a] || a, a); ann.add(o); });
  const mnames = {"medgemma": "MedGemma", "dermatollama": "DermatoLlama", "gpt53": "GPT-5.3"};
  meta.models.forEach(m => { const o = new Option(mnames[m] || m, m); mod.add(o); });
  const rnames = {"y16": "16 category", "y_mid": "6 category", "y3": "3 category"};
  meta.resolutions.forEach(r => { const o = new Option(rnames[r] || r, r); res.add(o); });
  if (meta.default_annotator) ann.value = meta.default_annotator;
  if (meta.default_resolution) res.value = meta.default_resolution;

  for (const id of ['annotator','model','resolution','colorby','showgt']) {
    $(id).addEventListener('change', loadPlot);
  }
  loadPlot();
}

init();
</script>
</body>
</html>""".replace("PLOTLY_SRC", PLOTLY_CDN)


# ── API ──────────────────────────────────────────────────────────────────

def api_meta():
    return D.meta()


def api_load(body: dict):
    annotator = body.get("annotator", "")
    model_short = body.get("model", "")
    resolution = body.get("resolution", "y_mid")
    color_by = body.get("color_by", "human_label")
    show_gt = body.get("show_gt", "off") == "on"

    if not annotator or not model_short:
        return {"error": "Select an annotator and model."}

    model_map = {"medgemma": "MedGemma", "dermatollama": "DermatoLlama", "gpt53": "GPT-5.3"}
    model_annot = model_map.get(model_short, model_short)

    try:
        rank_trans = D.load_all_ranks(annotator, model_annot, resolution)
        edits, non_edits, all_rows = D.load(annotator, model_annot, resolution)
    except Exception as e:
        return {"error": str(e)}

    categories = D.CATEGORY_ORDER.get(resolution, D.CATEGORY_ORDER["y_mid"])
    colors = D.COLORS.get(resolution, D.COLORS["y_mid"])

    import settings as S
    short_ann = S.ANNOTATOR_NAMES.get(annotator, annotator.split("@")[0] if "@" in annotator else annotator)
    model_display = {"medgemma": "MedGemma", "dermatollama": "DermatoLlama", "gpt53": "GPT-5.3"}.get(model_short, model_short)
    title_base = f"{short_ann} · {model_display} · {resolution}"

    n_total = len(all_rows)

    rank_figs = {}
    for rank in range(3):
        trans = rank_trans[rank]
        label = f"Top-{rank + 1} differential edits"
        rank_figs[f"rank{rank + 1}"] = P.arrow_timeline(
            trans, categories, colors,
            color_by=color_by,
            n_annotations=n_total,
            title=f"{label} — {title_base} ({len(trans)} edits)",
            rank_num=rank + 1,
            show_gt_stars=(show_gt and rank == 0),
        )

    times = D.review_times(annotator, model_annot)
    rank_figs["time"] = P.review_time_line(
        times,
        n_annotations=n_total,
        title=f"Time per review — {short_ann} · {model_display}",
    )

    n_edits = len(edits)

    summary_html = (
        f"<b>{n_total}</b> reviewed lesions. "
        f"Top-1: <b>{len(rank_trans[0])}</b> edits, "
        f"Top-2: <b>{len(rank_trans[1])}</b> edits, "
        f"Top-3: <b>{len(rank_trans[2])}</b> edits"
    )

    # Collect unique thumbnails for all case_ids in the current view
    case_ids = set()
    for rank_list in rank_trans:
        for t in rank_list:
            cid = t.get("case_id")
            if cid:
                case_ids.add(cid)
    thumbs = {cid: D.thumbnail_b64(cid) for cid in case_ids}
    thumbs = {k: v for k, v in thumbs.items() if v}

    return {
        "status": f"Loaded for {short_ann} / {model_display}.",
        "summary_html": summary_html,
        "n_total": n_total,
        "thumbs": thumbs,
        **rank_figs,
    }


# ── HTTP server ──────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path)
        if path.path == "/":
            self._bytes(INDEX_HTML.encode(), "text/html; charset=utf-8")
        elif path.path == "/api/meta":
            self._json(api_meta())
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlparse(self.path).path
        if url == "/api/load":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "bad request"})
                return
            self._json(api_load(body))
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        return

    def _json(self, payload):
        self._bytes(json.dumps(payload).encode(), "application/json")

    def _bytes(self, payload: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Human-edit visualization interface.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Human-edit viz at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
