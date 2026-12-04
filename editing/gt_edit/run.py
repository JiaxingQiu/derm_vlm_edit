#!/usr/bin/env python3
"""Ground-truth edits: sample p% of a VLM's y16 errors, bootstrap, score.

The VLM loads once. Each draw builds a new codebook from that draw's sample
and reuses the perturb and OOD scorers. Results land under
results/gt_edit/{tag}/{model}/p{p}/b{draw}/, away from the human-annotation
runs. A finished draw is skipped, so a resubmit continues.

Default config: dscope retrieval, PanDerm encoder, dscope scaler with
lang_scaler=1 (image-dominant). Override via settings.py or --scaler-dataset.

    python run.py --model medgemma --p 10
    python run.py --model dermatollama --p 50 --draw-offset 4 --n-draws 6
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

GT_ROOT = Path(__file__).resolve().parent
EDITING = GT_ROOT.parent
sys.path.insert(0, str(GT_ROOT))

import settings as S
from edits import draw_split, load_cases

for _entry in (EDITING / "shared", EDITING / "reliability", S.DERM_EDIT_ROOT):
    _path = str(_entry)
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _suite_cls():
    path = EDITING / "eval" / "run.py"
    spec = importlib.util.spec_from_file_location("derm_eval_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Suite, module.PERTURB_ROOT, module.OOD_ROOT


def _pending(perturb, ood, model_short, p, draw_ids, overwrite, resume, scaler_dataset=None):
    pending = []
    for draw in draw_ids:
        root = S.draw_dir(model_short, p, draw, scaler_dataset)
        perturb_out = root / "perturb"
        ood_out = root / "ood"
        do_perturb = perturb.eval.needs_compute(
            perturb_out, S.USER, model_short, overwrite=overwrite, resume=resume,
        )
        do_ood = ood.eval.needs_compute(
            ood_out, S.USER, model_short, overwrite=overwrite, resume=resume,
        )
        if do_perturb or do_ood:
            pending.append(draw)
    return pending


def _write_meta(root, model_short, p, draw, seed, n_errors, n_correct, edited, ood_rows):
    payload = {
        "model": model_short,
        "p": p,
        "draw": draw,
        "seed": seed,
        "retrieval_image": S.RETRIEVAL_IMAGE,
        "image_encoder": S.IMAGE_ENCODER,
        "scaler_dataset": S.SCALER_DATASET,
        "n_errors": n_errors,
        "n_correct": n_correct,
        "n_edited": len(edited),
        "n_held_errors": len(ood_rows) - n_correct,
        "n_ood": len(ood_rows),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(json.dumps(payload, indent=2))
    return payload


def run(model_short, p, *, n_draws, draw_offset, overwrite, resume, scaler_dataset=None):
    scaler_dataset = scaler_dataset or S.SCALER_DATASET
    errors, correct = load_cases(model_short, S.RETRIEVAL_IMAGE)
    print(
        f"{model_short}: {len(errors)} errors, {len(correct)} correct, "
        f"p={p} draws={draw_offset}..{draw_offset + n_draws - 1} "
        f"encoder={S.IMAGE_ENCODER} scaler={scaler_dataset} "
        f"retrieval={S.RETRIEVAL_IMAGE}",
        flush=True,
    )
    if not errors:
        print(f"skip {model_short}: no errors")
        return

    Suite, perturb_root, ood_root = _suite_cls()
    perturb = Suite(perturb_root)
    ood = Suite(ood_root)
    draw_ids = list(range(draw_offset, draw_offset + n_draws))
    pending = _pending(perturb, ood, model_short, p, draw_ids, overwrite, resume, scaler_dataset)
    if not pending:
        print(f"{model_short} p={p}: all {len(draw_ids)} draws loaded")
        return

    import config as C
    from retrieval_images import require_present

    perturb.activate()
    vlm = None
    vlm, config = perturb.eval.load_vlm(
        model_short,
        max_new_tokens=C.MAX_NEW_TOKENS,
        seed=S.BASE_SEED,
        embed_mode=S.EMBED_MODE,
        image_encoder=S.IMAGE_ENCODER,
        image_pool=S.IMAGE_POOL,
        text_encoder=S.TEXT_ENCODER,
        scaler_dataset=scaler_dataset,
        lang_scaler=S.LANG_SCALER,
        reject_threshold=S.REJECT_THRESHOLD,
    )
    try:
        for draw in draw_ids:
            root = S.draw_dir(model_short, p, draw, scaler_dataset)
            perturb_out = root / "perturb"
            ood_out = root / "ood"
            do_perturb = perturb.eval.needs_compute(
                perturb_out, S.USER, model_short, overwrite=overwrite, resume=resume,
            )
            do_ood = ood.eval.needs_compute(
                ood_out, S.USER, model_short, overwrite=overwrite, resume=resume,
            )
            if not do_perturb and not do_ood:
                print(f"p={p} b{draw:02d}: loaded", flush=True)
                continue
            seed = S.BASE_SEED + draw
            edited, locality, ood_rows = draw_split(errors, correct, p, seed)
            meta = _write_meta(
                root, model_short, p, draw, seed, len(errors), len(correct), edited, ood_rows,
            )
            print(
                f"p={p} b{draw:02d}: edit {meta['n_edited']}  "
                f"held errors {meta['n_held_errors']}  ood {meta['n_ood']}  "
                f"locality {len(locality)}  seed {seed}",
                flush=True,
            )
            require_present(edited, "edits")
            require_present(locality, "locality")
            require_present(ood_rows, "ood")
            started = time.time()
            perturb.activate()
            editor, queries = perturb.edit.edit(vlm, config, edited)
            if do_perturb:
                print(perturb.eval.run_suite(
                    editor, vlm, queries, user=S.USER, model_short=model_short,
                    out_dir=perturb_out, locality_edits=locality, seed=S.BASE_SEED,
                    norm_answer="y16", max_new_tokens=C.MAX_NEW_TOKENS, overwrite=overwrite,
                ), flush=True)
            else:
                print(f"p={p} b{draw:02d}: perturb loaded", flush=True)
            ood.activate()
            if do_ood:
                print(ood.eval.run_suite(
                    editor, vlm, queries, user=S.USER, model_short=model_short,
                    out_dir=ood_out, ood_rows=ood_rows,
                    norm_answer="y16", max_new_tokens=C.MAX_NEW_TOKENS, overwrite=overwrite,
                ), flush=True)
            else:
                print(f"p={p} b{draw:02d}: ood loaded", flush=True)
            del editor, queries
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            print(f"p={p} b{draw:02d}: done in {(time.time() - started) / 60:.1f} min", flush=True)
    finally:
        if vlm is not None:
            del vlm
            gc.collect()


def main():
    ap = argparse.ArgumentParser(description="Ground-truth y16 edits, one model and one p.")
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--p", required=True, type=float)
    ap.add_argument("--n-draws", type=int, default=S.N_DRAWS)
    ap.add_argument("--draw-offset", type=int, default=0)
    ap.add_argument("--scaler-dataset", default=None,
                    help="Override scaler dataset (default: settings.py value).")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.p != int(args.p) or args.p <= 0 or args.p > 100:
        ap.error("--p must be a whole number in 1..100")
    if args.n_draws < 1 or args.draw_offset < 0:
        ap.error("draws must start at 0 or later and include at least one")
    run(
        args.model, int(args.p),
        n_draws=args.n_draws, draw_offset=args.draw_offset,
        overwrite=args.overwrite, resume=not args.no_resume,
        scaler_dataset=args.scaler_dataset,
    )


if __name__ == "__main__":
    main()
