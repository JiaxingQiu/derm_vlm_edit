#!/usr/bin/env python3
"""Re-score saved gt_edit JSONs with the current normalizer.

No GPU needed. Reads each metric JSON under results/gt_edit/, re-runs
is_correct on the saved pred vs human_y16, and overwrites the summary
fields (correct, n_correct, score, and the OOD slice counts).

    python rescore.py              # rescore everything on disk
    python rescore.py --dry-run    # print what would change, write nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GT_ROOT = Path(__file__).resolve().parent          # edit_vlm/edit/gt/
EDITING = GT_ROOT.parent                           # edit_vlm/edit/
EVAL = EDITING.parent / "eval"                     # edit_vlm/eval/
for _entry in (EDITING / "shared", EVAL / "reliability"):
    _path = str(_entry)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import settings as S
from run_efficacy import is_correct


def _rescore_perturb(payload: dict) -> dict | None:
    if payload.get("metric") == "locality":
        return None
    n_ok = 0
    for case in payload["cases"]:
        grain = payload.get("norm_answer") or "y16"
        ok = is_correct(case["pred"], case["human_answer"], case["human_y16"], grain)
        case["correct"] = ok
        n_ok += int(ok)
    payload["n_correct"] = n_ok
    payload["n"] = len(payload["cases"])
    payload["score"] = n_ok / payload["n"] if payload["n"] else 0.0
    return payload


def _rescore_ood(payload: dict) -> dict:
    n_before = n_after = 0
    n_orig_wrong = n_fixed = n_orig_correct = n_kept = 0
    for case in payload["cases"]:
        pred_before = case.get("pred_before") or ""
        pred_after = case.get("pred") or ""
        grain = payload.get("norm_answer") or "y16"
        y16 = case.get("y16") or case.get("human_y16") or ""
        ok_before = is_correct(pred_before, y16, y16, grain)
        ok_after = is_correct(pred_after, y16, y16, grain)
        case["correct_before"] = ok_before
        case["correct"] = ok_after
        n_before += int(ok_before)
        n_after += int(ok_after)
        if ok_before:
            n_orig_correct += 1
            n_kept += int(ok_after)
        else:
            n_orig_wrong += 1
            n_fixed += int(ok_after)
    payload["n"] = len(payload["cases"])
    payload["n_correct"] = n_after
    payload["score"] = n_after / payload["n"] if payload["n"] else 0.0
    payload["n_correct_before"] = n_before
    payload["score_before"] = n_before / payload["n"] if payload["n"] else 0.0
    payload["n_orig_wrong"] = n_orig_wrong
    payload["n_fixed"] = n_fixed
    payload["n_orig_correct"] = n_orig_correct
    payload["n_kept"] = n_kept
    payload["n_broken"] = n_orig_correct - n_kept
    payload["n_retrieved"] = sum(1 for c in payload["cases"] if c.get("retrieved"))
    return payload


def rescore_all(dry_run: bool = False):
    base = S.results_base()
    if not base.is_dir():
        print(f"no results at {base}")
        return
    changed = total = 0
    for model_dir in sorted(base.iterdir()):
        if not model_dir.is_dir():
            continue
        for p_dir in sorted(model_dir.iterdir()):
            if not p_dir.is_dir():
                continue
            for b_dir in sorted(p_dir.iterdir()):
                if not b_dir.is_dir():
                    continue
                for sub, rescore_fn in [("perturb", _rescore_perturb), ("ood", _rescore_ood)]:
                    folder = b_dir / sub
                    if not folder.is_dir():
                        continue
                    for path in sorted(folder.glob("*.json")):
                        total += 1
                        old = json.loads(path.read_text())
                        old_correct = old.get("n_correct")
                        old_score = old.get("score")
                        new = rescore_fn(json.loads(path.read_text()))
                        if new is None:
                            continue
                        if new["n_correct"] != old_correct or abs(new["score"] - (old_score or 0)) > 1e-9:
                            changed += 1
                            tag = f"{model_dir.name}/{p_dir.name}/{b_dir.name}/{sub}/{path.name}"
                            print(
                                f"  {tag}: "
                                f"n_correct {old_correct}->{new['n_correct']}  "
                                f"score {old_score:.4f}->{new['score']:.4f}"
                            )
                            if not dry_run:
                                path.write_text(json.dumps(new, indent=2, ensure_ascii=False))
    action = "would change" if dry_run else "changed"
    print(f"\n{action} {changed}/{total} files")


def main():
    ap = argparse.ArgumentParser(description="Re-score gt_edit JSONs with the fixed normalizer.")
    ap.add_argument("--dry-run", action="store_true", help="Print changes without writing.")
    args = ap.parse_args()
    rescore_all(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
