#!/usr/bin/env python3
"""Inter-individual human-feedback edits: pool all annotators.

    python run.py --model medgemma --p 25
    python run.py --model dermatollama --p 50 --split stratified
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

INTER_ROOT = Path(__file__).resolve().parent       # edit_vlm/edit/human/inter/
HUMAN_ROOT = INTER_ROOT.parent                     # edit_vlm/edit/human/
EDITING = HUMAN_ROOT.parent                        # edit_vlm/edit/

sys.path.insert(0, str(INTER_ROOT))
for _entry in (HUMAN_ROOT, HUMAN_ROOT / "shared", EDITING / "shared",
               EDITING.parent / "eval" / "reliability", EDITING.parent.parent):
    _p = str(_entry)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import settings as S
from edits import load_pooled_annotations
from runner import run_draw_loop


def run(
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
    edits, non_edits, report = load_pooled_annotations(
        model=model_annot, resolution=resolution,
    )
    print(
        f"[inter] {model_short}: "
        f"{report['n_pooled_edits']} edits, {report['n_pooled_non_edits']} non-edits, "
        f"{report['n_dropped_conflicts']} conflicts dropped, "
        f"split={split}, resolution={resolution}, p={p}",
        flush=True,
    )

    run_draw_loop(
        edits=edits,
        non_edits=non_edits,
        model_short=model_short,
        user_tag="pooled",
        scope="inter",
        split=split,
        resolution=resolution,
        p=p,
        n_draws=n_draws,
        draw_offset=draw_offset,
        overwrite=overwrite,
        resume=resume,
        extra_meta={
            k: v for k, v in report.items() if k != "conflicts"
        } | {"n_conflicts": len(report.get("conflicts", []))},
    )


def main():
    ap = argparse.ArgumentParser(
        description="Inter-individual human-feedback edits (pooled annotators).",
    )
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--p", required=True, type=float)
    ap.add_argument("--split", default=S.DEFAULT_SPLIT,
                    choices=list(S.SPLIT_STRATEGIES))
    ap.add_argument("--resolution", default=S.DEFAULT_LABEL_RESOLUTION,
                    choices=list(S.LABEL_RESOLUTIONS))
    ap.add_argument("--n-draws", type=int, default=S.N_DRAWS)
    ap.add_argument("--draw-offset", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    if args.p != int(args.p) or args.p <= 0 or args.p > 100:
        ap.error("--p must be a whole number in 1..100")

    run(
        args.model, int(args.p),
        split=args.split,
        resolution=args.resolution,
        n_draws=args.n_draws,
        draw_offset=args.draw_offset,
        overwrite=args.overwrite,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
