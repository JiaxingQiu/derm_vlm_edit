"""Shared edit → eval loop for human-feedback experiments.

Factored from intra/run.py and inter/run.py so both call the same VLM loading,
draw iteration, and eval orchestration.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

_SHARED_ROOT = Path(__file__).resolve().parent     # edit_vlm/edit/human/shared/
_HUMAN_ROOT = _SHARED_ROOT.parent                  # edit_vlm/edit/human/
_EDITING = _HUMAN_ROOT.parent                      # edit_vlm/edit/
_EVAL = _EDITING.parent / "eval"                   # edit_vlm/eval/

for _entry in (_HUMAN_ROOT, _EDITING / "shared", _EVAL / "reliability",
               _EDITING.parent.parent):
    _p = str(_entry)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import settings as S
from splits import split_longitudinal, split_stratified


def load_eval_suites():
    """Import the perturb and OOD evaluation Suite classes."""
    path = _EVAL / "run.py"
    spec = importlib.util.spec_from_file_location("derm_eval_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Suite, module.PERTURB_ROOT, module.OOD_ROOT


def load_vlm(perturb_suite, model_short: str):
    """Load a VLM once using the shared human-edit settings."""
    import config as C
    return perturb_suite.eval.load_vlm(
        model_short,
        max_new_tokens=C.MAX_NEW_TOKENS,
        seed=S.BASE_SEED,
        embed_mode=S.EMBED_MODE,
        image_encoder=S.IMAGE_ENCODER,
        image_pool=S.IMAGE_POOL,
        text_encoder=S.TEXT_ENCODER,
        scaler_dataset=S.SCALER_DATASET,
        lang_scaler=S.LANG_SCALER,
        reject_threshold=S.REJECT_THRESHOLD,
        reject_mode=S.REJECT_MODE,
        tune_reject_every=S.TUNE_REJECT_EVERY,
    )


def write_meta(root: Path, payload: dict) -> dict:
    """Write a ``meta.json`` into *root* and return the payload."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(json.dumps(payload, indent=2))
    return payload


def run_draw_loop(
    *,
    edits: list[dict],
    non_edits: list[dict],
    model_short: str,
    user_tag: str,
    scope: str,
    split: str,
    resolution: str,
    p: float,
    n_draws: int = S.N_DRAWS,
    draw_offset: int = 0,
    overwrite: bool = False,
    resume: bool = True,
    extra_meta: dict | None = None,
):
    """Core draw loop shared by intra and inter runners.

    Parameters
    ----------
    edits, non_edits : annotation rows (from ``annotations.load_annotations``
        or ``inter.edits.load_pooled_annotations``).
    user_tag : str
        User identifier stored in result filenames (annotator email or ``"pooled"``).
    scope : ``"intra"`` or ``"inter"``.
    extra_meta : extra fields merged into ``meta.json`` for each draw.
    """
    import config as C

    if not edits:
        print(f"  [{scope}] no edits, skip")
        return

    from retrieval_images import attach, require_present

    attach(edits, S.RETRIEVAL_IMAGE)
    attach(non_edits, S.RETRIEVAL_IMAGE)
    if S.CROP != "none":
        from retrieval_crop import apply_crop

        apply_crop(edits, S.CROP)
        apply_crop(non_edits, S.CROP)
    require_present(edits, "edits")
    require_present(non_edits, "non-edits")

    Suite, perturb_root, ood_root = load_eval_suites()
    perturb = Suite(perturb_root)
    ood = Suite(ood_root)

    perturb.activate()
    vlm, config = load_vlm(perturb, model_short)

    try:
        for draw in range(draw_offset, draw_offset + n_draws):
            root = S.draw_dir(scope, user_tag, model_short, int(p), draw,
                              split=split, label_resolution=resolution)
            perturb_out = root / "perturb"
            ood_out = root / "ood"

            do_perturb = perturb.eval.needs_compute(
                perturb_out, user_tag, model_short,
                overwrite=overwrite, resume=resume,
            )
            do_ood = ood.eval.needs_compute(
                ood_out, user_tag, model_short,
                overwrite=overwrite, resume=resume,
            )
            if not do_perturb and not do_ood:
                print(f"  p={p} b{draw:02d}: loaded", flush=True)
                continue

            seed = S.BASE_SEED + draw

            if split == "longitudinal":
                edit_set, locality, ood_generality = \
                    split_longitudinal(edits, non_edits, p)
            elif split == "stratified":
                edit_set, locality, ood_generality = \
                    split_stratified(edits, non_edits, p, seed)
            else:
                raise ValueError(f"unknown split: {split!r}")

            ood_rows = ood_generality + locality

            meta = {
                "scope": scope,
                "model": model_short,
                "p": int(p),
                "draw": draw,
                "seed": seed,
                "split": split,
                "label_resolution": resolution,
                "norm_answer": C.NORM_ANSWER,
                "n_edit_set": len(edit_set),
                "n_locality": len(locality),
                "n_ood": len(ood_rows),
                **(extra_meta or {}),
            }
            write_meta(root, meta)

            print(
                f"  p={p} b{draw:02d}: {meta['n_edit_set']} edits, "
                f"{len(locality)} locality, {len(ood_rows)} ood",
                flush=True,
            )

            started = time.time()
            perturb.activate()
            editor, queries = perturb.edit.edit(vlm, config, edit_set)

            if do_perturb:
                print(perturb.eval.run_suite(
                    editor, vlm, queries, user=user_tag,
                    model_short=model_short, out_dir=perturb_out,
                    locality_edits=locality, seed=S.BASE_SEED,
                    norm_answer=C.NORM_ANSWER,
                    max_new_tokens=C.MAX_NEW_TOKENS,
                    overwrite=overwrite,
                ), flush=True)

            ood.activate()
            if do_ood:
                print(ood.eval.run_suite(
                    editor, vlm, queries, user=user_tag,
                    model_short=model_short, out_dir=ood_out,
                    ood_rows=ood_rows, norm_answer=C.NORM_ANSWER,
                    max_new_tokens=C.MAX_NEW_TOKENS,
                    overwrite=overwrite,
                ), flush=True)

            del editor, queries
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            print(
                f"  p={p} b{draw:02d}: done in "
                f"{(time.time() - started) / 60:.1f} min",
                flush=True,
            )
    finally:
        if vlm is not None:
            del vlm
            gc.collect()
