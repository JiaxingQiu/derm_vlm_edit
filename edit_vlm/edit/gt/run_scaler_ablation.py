#!/usr/bin/env python3
"""Quick scaler ablation: p=10, 1 draw.

The VLM loads once. For each scaler the codebook is rebuilt and reliability,
text generality, and strong image generality are scored. A metric already on
disk is kept. Results land under
results/gt_edit/scaler_ablation/{model}/s{scaler}/.

    python run_scaler_ablation.py --model medgemma
    python run_scaler_ablation.py --model medgemma --lang-scalers 0 1 3 5 7
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

GT_ROOT = Path(__file__).resolve().parent          # edit_vlm/edit/gt/
EDITING = GT_ROOT.parent                           # edit_vlm/edit/
EVAL = EDITING.parent / "eval"                     # edit_vlm/eval/
sys.path.insert(0, str(GT_ROOT))

import settings as S

for _entry in (EDITING / "shared", EVAL / "reliability", S.DERM_EDIT_ROOT):
    _path = str(_entry)
    if _path not in sys.path:
        sys.path.insert(0, _path)

P = 10
SEED = S.BASE_SEED
METRICS = ("reliability", "text_generality", "image_generality")


def _out_dir(model_short: str, scaler: float) -> Path:
    tag = f"{scaler:g}"
    root = "scaler_ablation" + S.grain_suffix()
    return S.DERM_EDIT_ROOT / "results" / "gt_edit" / root / model_short / f"s{tag}"


def _suite_cls():
    path = EVAL / "run.py"
    spec = importlib.util.spec_from_file_location("derm_eval_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Suite, module.PERTURB_ROOT


def _write(out_dir, metric, model_short, annot, n_ok, rows):
    from retrieval_diagnostics import diagnostics

    n = len(rows)
    payload = {
        "user": S.USER,
        "model": annot,
        "short_model": model_short,
        "metric": metric,
        "n": n,
        "n_correct": n_ok,
        "score": n_ok / n if n else 0.0,
        "cases": rows,
        **diagnostics(rows),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{metric}__{S.USER}__{model_short}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"  {metric}: {n_ok}/{n} = {payload['score']:.4f}")
    return payload


def run(model_short: str, scalers: list[float]):
    from edits import draw_split, load_cases

    errors, correct = load_cases(model_short, S.RETRIEVAL_IMAGE)
    print(f"{model_short}: {len(errors)} errors, p={P}, scalers={scalers}", flush=True)
    if not errors:
        print("no errors, skip")
        return

    edited, locality, _ = draw_split(errors, correct, P, SEED)
    print(f"  {len(edited)} edits from draw 0", flush=True)

    Suite, perturb_root = _suite_cls()
    perturb = Suite(perturb_root)
    perturb.activate()

    import config as C
    from retrieval_images import require_present
    require_present(edited, "edits")

    import torch
    from edit_vlm.reasonedit import ReasonEdit, VQAModel, load_config

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = load_config(
        model_short, device=device, batch_size=1,
        max_new_tokens=C.MAX_NEW_TOKENS, seed=SEED,
        # Folders are scaler_ablation/.../s{scaler} and do not name the tower.
        mode=S.EMBED_MODE, image_encoder="panderm",
        image_encoder_pool=S.IMAGE_POOL, text_encoder=S.TEXT_ENCODER,
        scaler_dataset=S.SCALER_DATASET,
        reject_threshold_pct=S.REJECT_THRESHOLD,
    )
    config.editor.fact_template = C.FACT_TEMPLATE

    from run_efficacy import resolve_layers
    vlm = VQAModel(config)
    resolve_layers(vlm, config)
    print(f"  VLM loaded on {device}", flush=True)

    annot = C.MODEL_SHORT_TO_ANNOT[model_short]
    from derm_dataset import DermEditDataset

    for scaler in scalers:
        out = _out_dir(model_short, scaler)
        missing = [
            metric for metric in METRICS
            if not (out / f"{metric}__{S.USER}__{model_short}.json").exists()
        ]
        if not missing:
            print(f"\nscaler={scaler:g}: already on disk, skip", flush=True)
            continue

        print(f"\nscaler={scaler:g}: building codebook  missing={', '.join(missing)}", flush=True)
        started = time.time()

        config.editor.lang_scaler = float(scaler)
        editor = ReasonEdit(config, vlm)
        print(f"  lang_scaler={editor.lang_scaler:g}", flush=True)
        queries = DermEditDataset(config, edited)
        queries.set_dataloader()
        editor.edit(config, edit_ds=queries)

        perturb.activate()
        common = dict(norm_answer=C.NORM_ANSWER, max_new_tokens=C.MAX_NEW_TOKENS)
        if "reliability" in missing:
            n_ok, rows = perturb.eval.eval_reliability(editor, vlm, queries, **common)
            _write(out, "reliability", model_short, annot, n_ok, rows)
        if "text_generality" in missing:
            n_ok, rows = perturb.eval.eval_text(
                editor, vlm, queries, seed=SEED, user=S.USER, model_short=model_short, **common,
            )
            _write(out, "text_generality", model_short, annot, n_ok, rows)
        if "image_generality" in missing:
            n_ok, rows = perturb.eval.eval_image(
                editor, vlm, queries, seed=SEED, user=S.USER, model_short=model_short,
                strong=True, **common,
            )
            _write(out, "image_generality", model_short, annot, n_ok, rows)

        del editor
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  done in {(time.time() - started) / 60:.1f} min", flush=True)

    del vlm
    gc.collect()


def main():
    ap = argparse.ArgumentParser(description="Scaler ablation: p=10, 1 draw, strong image generality.")
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--lang-scalers", nargs="+", type=float, default=[0, 1, 3, 5, 7],
                    help="Scaler values to test (default: 0 1 3 5 7).")
    args = ap.parse_args()
    run(args.model, args.lang_scalers)


if __name__ == "__main__":
    main()
