#!/usr/bin/env python3
"""Intra-individual human-feedback edits: one annotator, one VLM, one split.

    python run.py --annotator jesse.y.liu.md@gmail.com --model medgemma --p 25
    python run.py --annotator jesse.y.liu.md@gmail.com --model dermatollama \
                  --p 50 --split stratified --resolution y16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

INTRA_ROOT = Path(__file__).resolve().parent       # edit_vlm/edit/human/intra/
HUMAN_ROOT = INTRA_ROOT.parent                     # edit_vlm/edit/human/
EDITING = HUMAN_ROOT.parent                        # edit_vlm/edit/

for _entry in (HUMAN_ROOT, HUMAN_ROOT / "shared", EDITING / "shared",
               EDITING.parent / "eval" / "reliability", EDITING.parent.parent):
    _p = str(_entry)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import settings as S
from annotations import load_annotations
from runner import run_draw_loop


def run(
    annotator: str,
    model_short: str,
    p: float,
    *,
    split: str = S.DEFAULT_SPLIT,
    resolution: str = S.DEFAULT_LABEL_RESOLUTION,
    n_draws: int = S.N_DRAWS,
    draw_offset: int = 0,
    overwrite: bool = False,
    resume: bool = True,
):
    import config as C

    model_annot = C.MODEL_SHORT_TO_ANNOT[model_short]
    edits, non_edits = load_annotations(annotator, model_annot, resolution)
    print(
        f"[intra] {annotator} / {model_short}: "
        f"{len(edits)} edits, {len(non_edits)} non-edits, "
        f"split={split}, resolution={resolution}, p={p}",
        flush=True,
    )

    run_draw_loop(
        edits=edits,
        non_edits=non_edits,
        model_short=model_short,
        user_tag=annotator,
        scope="intra",
        split=split,
        resolution=resolution,
        p=p,
        n_draws=n_draws,
        draw_offset=draw_offset,
        overwrite=overwrite,
        resume=resume,
        extra_meta={
            "annotator": annotator,
            "n_edits_total": len(edits),
            "n_nonedits_total": len(non_edits),
        },
    )


def main():
    ap = argparse.ArgumentParser(
        description="Intra-individual human-feedback edits.",
    )
    ap.add_argument("--annotator", required=True,
                    help="Annotator login_id.")
    ap.add_argument("--model", required=True, choices=list(S.MODELS),
                    help="VLM short name.")
    ap.add_argument("--p", required=True, type=float,
                    help="Edit fraction (1–100).")
    ap.add_argument("--split", default=S.DEFAULT_SPLIT,
                    choices=list(S.SPLIT_STRATEGIES),
                    help="Split strategy.")
    ap.add_argument("--resolution", default=S.DEFAULT_LABEL_RESOLUTION,
                    choices=list(S.LABEL_RESOLUTIONS),
                    help="Label resolution for defining errors.")
    ap.add_argument("--n-draws", type=int, default=S.N_DRAWS)
    ap.add_argument("--draw-offset", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    if args.p != int(args.p) or args.p <= 0 or args.p > 100:
        ap.error("--p must be a whole number in 1..100")

    run(
        args.annotator, args.model, int(args.p),
        split=args.split,
        resolution=args.resolution,
        n_draws=args.n_draws,
        draw_offset=args.draw_offset,
        overwrite=args.overwrite,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
