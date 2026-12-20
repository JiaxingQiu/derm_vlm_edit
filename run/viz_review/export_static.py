#!/usr/bin/env python3
"""Pre-compute every (annotator × model × resolution × color_by × show_gt) combo
and bake the results into a single self-contained HTML file.

Usage:
    python export_static.py                  # writes viz.html in this dir
    python export_static.py -o ~/Desktop/human_edits.html
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as D
import plots as P
import settings as S

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.27.0.min.js"
COLOR_BY_OPTIONS = ["human_label", "model_label"]
SHOW_GT_OPTIONS = ["off", "on"]


def _build_payload(
    annotator: str,
    model_short: str,
    resolution: str,
    color_by: str,
    show_gt: str,
) -> dict:
    """Same logic as app.api_load but without error-wrapping."""
    model_map = {"medgemma": "MedGemma", "dermatollama": "DermatoLlama", "gpt53": "GPT-5.3"}
    model_annot = model_map.get(model_short, model_short)
    show_gt_on = show_gt == "on"

    rank_trans = D.load_all_ranks(annotator, model_annot, resolution)
    edits, non_edits, all_rows = D.load(annotator, model_annot, resolution)

    categories = D.CATEGORY_ORDER.get(resolution, D.CATEGORY_ORDER["y_mid"])
    colors = D.COLORS.get(resolution, D.COLORS["y_mid"])

    short_ann = S.ANNOTATOR_NAMES.get(
        annotator, annotator.split("@")[0] if "@" in annotator else annotator
    )
    model_display = model_map.get(model_short, model_short)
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
            show_gt_stars=(show_gt_on and rank == 0),
        )

    times = D.review_times(annotator, model_annot)
    rank_figs["time"] = P.review_time_line(
        times,
        n_annotations=n_total,
        title=f"Time per review — {short_ann} · {model_display}",
    )

    summary_html = (
        f"<b>{n_total}</b> reviewed lesions. "
        f"Top-1: <b>{len(rank_trans[0])}</b> edits, "
        f"Top-2: <b>{len(rank_trans[1])}</b> edits, "
        f"Top-3: <b>{len(rank_trans[2])}</b> edits"
    )

    return {
        "status": f"Loaded for {short_ann} / {model_display}.",
        "summary_html": summary_html,
        "n_total": n_total,
        **rank_figs,
    }


def _key(annotator, model, resolution, color_by, show_gt):
    return f"{annotator}|{model}|{resolution}|{color_by}|{show_gt}"


def precompute_all():
    """Return (meta_dict, all_data_dict, thumbs_dict)."""
    meta = D.meta()
    all_data = {}
    combos = [
        (a, m, r, c, g)
        for a in meta["annotators"]
        for m in meta["models"]
        for r in meta["resolutions"]
        for c in COLOR_BY_OPTIONS
        for g in SHOW_GT_OPTIONS
    ]
    total = len(combos)
    for i, (a, m, r, c, g) in enumerate(combos, 1):
        short = S.ANNOTATOR_NAMES.get(a, a.split("@")[0])
        print(f"  [{i}/{total}] {short} / {m} / {r} / {c} / gt={g} ...", end=" ", flush=True)
        try:
            payload = _build_payload(a, m, r, c, g)
            all_data[_key(a, m, r, c, g)] = payload
            print("OK")
        except Exception as e:
            print(f"SKIP ({e})")
    thumbs = dict(D._THUMB_CACHE)
    print(f"  {len(thumbs)} unique thumbnails cached.")
    return meta, all_data, thumbs


STATIC_HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Human Edit Explorer</title>
<script src="__PLOTLY_CDN__"></script>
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
const META = __META_JSON__;
const ALL_DATA = __ALL_DATA_JSON__;
const THUMBS = __THUMBS_JSON__;

const $ = id => document.getElementById(id);

function dataKey(a, m, r, c, g) { return a + '|' + m + '|' + r + '|' + c + '|' + g; }

function loadPlot() {
  const key = dataKey(
    $('annotator').value, $('model').value,
    $('resolution').value, $('colorby').value, $('showgt').value
  );
  const data = ALL_DATA[key];
  if (!data) { $('status').textContent = 'No data for this combination.'; return; }
  $('status').textContent = data.status;
  $('summary').innerHTML = data.summary_html;
  for (const k of ['rank1','rank2','rank3','time']) {
    Plotly.react(k, data[k].data, data[k].layout, {responsive: true});
  }
  attachThumbHover();
}

function attachThumbHover() {
  const box = $('hover-info'), img = $('hover-img'), txt = $('hover-text');
  let justPinned = 0;
  function showBox(pt, ev) {
    const [html, caseId] = pt.customdata;
    const b64 = caseId && THUMBS[caseId];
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

(function init() {
  const ann = $('annotator'), mod = $('model'), res = $('resolution');
  const names = META.annotator_names || {};
  META.annotators.forEach(a => { ann.add(new Option(names[a] || a, a)); });
  const mnames = {"medgemma": "MedGemma", "dermatollama": "DermatoLlama", "gpt53": "GPT-5.3"};
  META.models.forEach(m => { mod.add(new Option(mnames[m] || m, m)); });
  const rnames = {"y16": "16 category", "y_mid": "6 category", "y3": "3 category"};
  META.resolutions.forEach(r => { res.add(new Option(rnames[r] || r, r)); });
  if (META.default_annotator) ann.value = META.default_annotator;
  if (META.default_resolution) res.value = META.default_resolution;
  ['annotator','model','resolution','colorby','showgt'].forEach(id => {
    $(id).addEventListener('change', loadPlot);
  });
  loadPlot();
})();
</script>
</body>
</html>"""


def build_html(meta: dict, all_data: dict, thumbs: dict) -> str:
    html = STATIC_HTML
    html = html.replace("__PLOTLY_CDN__", PLOTLY_CDN)
    html = html.replace("__META_JSON__", json.dumps(meta, separators=(",", ":")))
    html = html.replace("__ALL_DATA_JSON__", json.dumps(all_data, separators=(",", ":")))
    html = html.replace("__THUMBS_JSON__", json.dumps(thumbs, separators=(",", ":")))
    return html


def main():
    ap = argparse.ArgumentParser(description="Export static human-edit viz HTML.")
    ap.add_argument("-o", "--output", default=str(HERE / "viz.html"),
                    help="Output path (default: viz.html in this directory)")
    args = ap.parse_args()

    print("Pre-computing all combinations ...")
    meta, all_data, thumbs = precompute_all()
    print(f"\n{len(all_data)} combinations computed.")

    html = build_html(meta, all_data, thumbs)
    out = Path(args.output)
    out.write_text(html, encoding="utf-8")
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"Written to {out}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
