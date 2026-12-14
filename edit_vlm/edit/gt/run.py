#!/usr/bin/env python3
"""Ground-truth edits: sample p% of a VLM's errors, bootstrap, score.

Errors and scores use ``config.NORM_ANSWER`` (default y_mid).

The VLM loads once. Each draw builds a new codebook from that draw's sample
and reuses the perturb and OOD scorers. Results land under
results/gt_edit/{tag}/{model}/p{p}/b{draw}/, away from the human-annotation
runs. A finished draw is skipped, so a resubmit continues.

Default config: dscope retrieval, DermFM encoder, image-only keys
(lang_scaler=0), YOLO lesion crop, and the auto gate retuned every 25 edits.
Pass --image-encoder panderm --lang-scaler 1 --crop none --reject-mode fixed
for the old dual PanDerm baseline. Other towers: monet, biomedclip, dinov2,
dermfm-aligned. Override the scaler dataset with --scaler-dataset.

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

GT_ROOT = Path(__file__).resolve().parent          # edit_vlm/edit/gt/
EDITING = GT_ROOT.parent                           # edit_vlm/edit/
EVAL = EDITING.parent / "eval"                     # edit_vlm/eval/
sys.path.insert(0, str(GT_ROOT))

import settings as S
from edits import draw_split, load_cases

for _entry in (EDITING / "shared", EVAL / "reliability", S.DERM_EDIT_ROOT):
    _path = str(_entry)
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _suite_cls():
    path = EVAL / "run.py"
    spec = importlib.util.spec_from_file_location("derm_eval_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Suite, module.PERTURB_ROOT, module.OOD_ROOT


def _axes(scaler_dataset, image_encoder, crop, reject_mode, lang_scaler, tune_reject_every, split):
    return dict(
        scaler_dataset=scaler_dataset,
        image_encoder=image_encoder,
        crop=crop,
        reject_mode=reject_mode,
        lang_scaler=lang_scaler,
        tune_reject_every=tune_reject_every,
        split=split,
    )


def _path_axes(axes):
    """Folder knobs only. ``split`` is stored in meta.json and does not name the folder."""
    return {key: value for key, value in axes.items() if key != "split"}


def _pending(perturb, ood, model_short, p, draw_ids, overwrite, resume, axes):
    pending = []
    path_axes = _path_axes(axes)
    for draw in draw_ids:
        root = S.draw_dir(model_short, p, draw, **path_axes)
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


def _write_meta(root, model_short, p, draw, seed, n_errors, n_correct, edited, ood_rows, axes):
    import config as C

    payload = {
        "model": model_short,
        "p": p,
        "draw": draw,
        "seed": seed,
        "norm_answer": C.NORM_ANSWER,
        "retrieval_image": S.RETRIEVAL_IMAGE,
        "image_encoder": axes["image_encoder"],
        "crop": axes["crop"],
        "reject_mode": axes["reject_mode"],
        "tune_reject_every": axes["tune_reject_every"],
        "split": axes["split"],
        "lang_scaler": axes["lang_scaler"],
        "scaler_dataset": axes["scaler_dataset"],
        "n_errors": n_errors,
        "n_correct": n_correct,
        "n_edited": len(edited),
        "n_held_errors": len(ood_rows) - n_correct,
        "n_ood": len(ood_rows),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(json.dumps(payload, indent=2))
    return payload


def run(model_short, p, *, n_draws, draw_offset, overwrite, resume,
        scaler_dataset=None, image_encoder=None, crop=None, reject_mode=None,
        lang_scaler=None, tune_reject_every=None, split=None):
    axes = _axes(
        scaler_dataset or S.SCALER_DATASET,
        image_encoder or S.IMAGE_ENCODER,
        crop or S.CROP,
        reject_mode or S.REJECT_MODE,
        S.LANG_SCALER if lang_scaler is None else float(lang_scaler),
        S.TUNE_REJECT_EVERY if tune_reject_every is None else int(tune_reject_every),
        split or S.SPLIT,
    )
    errors, correct = load_cases(model_short, S.RETRIEVAL_IMAGE)
    print(
        f"{model_short}: {len(errors)} errors, {len(correct)} correct, "
        f"p={p} draws={draw_offset}..{draw_offset + n_draws - 1} "
        f"encoder={axes['image_encoder']} scaler={axes['scaler_dataset']} "
        f"lang_scaler={axes['lang_scaler']:g} crop={axes['crop']} "
        f"reject={axes['reject_mode']} tune_reject_every={axes['tune_reject_every']} "
        f"split={axes['split']} "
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
    pending = _pending(perturb, ood, model_short, p, draw_ids, overwrite, resume, axes)
    if not pending:
        print(f"{model_short} p={p}: all {len(draw_ids)} draws loaded")
        return
    if axes["crop"] != "none":
        from retrieval_crop import apply_crop
        apply_crop(errors, axes["crop"])
        apply_crop(correct, axes["crop"])

    import config as C
    from retrieval_images import require_present

    perturb.activate()
    vlm = None
    vlm, config = perturb.eval.load_vlm(
        model_short,
        max_new_tokens=C.MAX_NEW_TOKENS,
        seed=S.BASE_SEED,
        embed_mode=S.EMBED_MODE,
        image_encoder=axes["image_encoder"],
        image_pool=S.IMAGE_POOL,
        text_encoder=S.TEXT_ENCODER,
        scaler_dataset=axes["scaler_dataset"],
        lang_scaler=axes["lang_scaler"],
        reject_threshold=S.REJECT_THRESHOLD,
        reject_mode=axes["reject_mode"],
        tune_reject_every=axes["tune_reject_every"],
    )
    try:
        path_axes = _path_axes(axes)
        for draw in draw_ids:
            root = S.draw_dir(model_short, p, draw, **path_axes)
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
            edited, locality, ood_rows = draw_split(
                errors, correct, p, seed, split=axes["split"],
            )
            meta = _write_meta(
                root, model_short, p, draw, seed, len(errors), len(correct), edited, ood_rows,
                axes,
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
                    norm_answer=C.NORM_ANSWER, max_new_tokens=C.MAX_NEW_TOKENS, overwrite=overwrite,
                ), flush=True)
            else:
                print(f"p={p} b{draw:02d}: perturb loaded", flush=True)
            ood.activate()
            if do_ood:
                print(ood.eval.run_suite(
                    editor, vlm, queries, user=S.USER, model_short=model_short,
                    out_dir=ood_out, ood_rows=ood_rows,
                    norm_answer=C.NORM_ANSWER, max_new_tokens=C.MAX_NEW_TOKENS, overwrite=overwrite,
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
    ap = argparse.ArgumentParser(description="Ground-truth edits, one model and one p.")
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--p", required=True, type=float)
    ap.add_argument("--n-draws", type=int, default=S.N_DRAWS)
    ap.add_argument("--draw-offset", type=int, default=0)
    ap.add_argument("--image-encoder", default=S.IMAGE_ENCODER, choices=S.IMAGE_ENCODERS,
                    help="Retrieval tower. Default is dermfm (DermFM-Zero pre-head vector).")
    ap.add_argument("--crop", default=S.CROP, choices=S.CROPS,
                    help="Lesion crop of the retrieval image. Default is yolo_lesion. none keeps the raw dscope file.")
    ap.add_argument("--reject-mode", default=S.REJECT_MODE, choices=S.REJECT_MODES,
                    help="fixed is the percentile gate. auto calibrates it from image probes.")
    ap.add_argument("--tune-reject-every", type=int, default=None,
                    help="Auto gate retune interval, in edits. Default is settings.TUNE_REJECT_EVERY (25). 0 tunes once at the end of the batch.")
    ap.add_argument("--split", default=S.SPLIT, choices=S.SPLITS,
                    help="How the edit fraction of the errors is chosen. ymid keeps each class share. random is unstratified.")
    ap.add_argument("--lang-scaler", type=float, default=None,
                    help="Text weight. Default is settings.LANG_SCALER (0, image-only). 1 is the old dual key.")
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
        image_encoder=args.image_encoder,
        crop=args.crop,
        reject_mode=args.reject_mode,
        lang_scaler=args.lang_scaler,
        tune_reject_every=args.tune_reject_every,
        split=args.split,
    )


if __name__ == "__main__":
    main()
