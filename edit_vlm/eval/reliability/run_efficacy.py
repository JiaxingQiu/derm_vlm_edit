"""Reliability runner: does ReasonEdit flip the model's top-1 to the human answer?

Pipeline for a given (user, model):
  1. Build the edit set = the model's top-1 errors (baseline top-1 acc = 0).
  2. Baseline: ask the same top-3 differential question as the annotation
     interface; extract and record top-1.
  3. Edit: store the human top-1 as an IKE fact
     ("New Fact: The most likely differential is {answer}.")
     keyed by <image, question> (dual_sbert).
  4. Apply retrieval + re-ask the same top-3 question; extract top-1.
  5. Report reliability (top-1 accuracy vs human correction) before vs after.

Run this AFTER creating a working env (see env/). This script does the compute.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent                            # edit_vlm/eval/reliability/
SHARED = PKG.parent.parent / "edit" / "shared"                   # edit_vlm/edit/shared/
sys.path.insert(0, str(SHARED))

import config as C
from data_engineering.normalize_dx import Y16_TO_Y_MID, match_y16, match_y_mid, normalize
from data_engineering.build_edit_set import build as build_edit_set

sys.path.insert(0, str(C.DERM_EDIT_ROOT))


def is_correct(pred_text: str, human_norm: str, human_y16, mode: str | None = None) -> bool:
    """Match extracted top-1 to the human answer.

    ``y_mid`` collapses the canonical human y16 through ``Y16_TO_Y_MID``.
    Every other mode, including the default, keeps the existing y16 match.
    """
    if mode == "y_mid":
        target = Y16_TO_Y_MID.get(human_y16) if human_y16 else None
        return bool(target) and match_y_mid(pred_text, target)
    return match_y16(pred_text, human_y16) if human_y16 else False


def resolve_layers(model, config):
    """Correct best-guess inner_params_* against the actually-loaded model tree."""
    from edit_vlm.reasonedit.utils import validate_and_correct_param_name

    for attr in ("inner_params_vision", "inner_params_lang", "inner_params"):
        names = getattr(config.model, attr, None) or []
        resolved = [validate_and_correct_param_name(model.model, n) for n in names]
        setattr(config.model, attr, resolved)
        print(f"[layers] {attr}: {resolved}", flush=True)


def result_path(user, model_short, tag="standalone"):
    safe = user.replace("@", "_at_").replace(".", "_")
    prefix = "reliability_standalone" if tag == "standalone" else "reliability"
    return C.RESULTS_DIR / f"{prefix}__{safe}__{model_short}.json"


def evaluate(user, model_short, model, config, *,
             rationale_mode=None, norm_answer=None, subsample=0,
             max_new_tokens=None, tag="standalone"):
    """One (user, model) reliability run. Writes a JSON and returns it."""
    from edit_vlm.reasonedit import ReasonEdit
    from derm_dataset import DermEditDataset

    rationale_mode = rationale_mode or C.RATIONALE_MODE
    norm_answer = norm_answer or C.NORM_ANSWER
    max_new_tokens = max_new_tokens or getattr(config, "max_new_tokens", C.MAX_NEW_TOKENS)
    annot = C.MODEL_SHORT_TO_ANNOT[model_short]
    edits, _ = build_edit_set(user, annot, rationale_mode, write=True, norm_answer=norm_answer)
    if subsample:
        edits = edits[:subsample]
    if not edits:
        print(f"skip {user} / {model_short}")
        return None

    ds = DermEditDataset(config, edits)
    ds.set_dataloader()
    ds.task_generate(model, use_cache=True, max_new_tokens=max_new_tokens)
    pre = [ex.get("pred", {}) for ex in ds.data]
    editor = ReasonEdit(config, model)
    editor.edit(config, edit_ds=ds)
    editor.apply_to_dataset(ds)
    ds.task_generate(model, use_cache=True, max_new_tokens=max_new_tokens)
    post = [ex.get("pred", {}) for ex in ds.data]
    retr = {r["uid"]: r.get("facts", []) for r in (editor.last_retrieval_log or [])}

    rows, n_pre, n_post = [], 0, 0
    for ex, pa, qa in zip(ds.data, pre, post):
        pc = is_correct(pa.get("answer", ""), ex["answer"], ex.get("human_top1_y16"), norm_answer)
        qc = is_correct(qa.get("answer", ""), ex["answer"], ex.get("human_top1_y16"), norm_answer)
        n_pre += int(pc)
        n_post += int(qc)
        rows.append({
            "uid": ex["uid"], "case_id": ex.get("case_id"),
            "model_top1": ex.get("model_top1"),
            "human_top1": ex.get("human_top1_raw"),
            "human_norm": ex["answer"], "human_y16": ex.get("human_top1_y16"),
            "pred_pre": pa.get("answer", ""), "pred_post": qa.get("answer", ""),
            "pred_pre_raw": pa.get("raw", ""), "pred_post_raw": qa.get("raw", ""),
            "correct_pre": pc, "correct_post": qc,
            "retrieved_facts": retr.get(ex["uid"], []),
        })
    n = len(rows)
    n_pre = C.cap_before(n_pre)
    result = {
        "user": user, "model": annot, "short_model": model_short,
        "rationale_mode": rationale_mode, "norm_answer": norm_answer,
        "question": C.QUESTION, "fact_template": C.FACT_TEMPLATE,
        "embed_mode": getattr(config.editor, "mode", None),
        "lang_scaler": float(getattr(editor, "lang_scaler", 0)),
        "n_edits": n,
        "reliability_pre": n_pre / n if n else 0.0,
        "reliability_post": n_post / n if n else 0.0,
        "n_correct_pre": n_pre, "n_correct_post": n_post,
        "cases": rows,
    }
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    out = result_path(user, model_short, tag)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{user} / {model_short}: {n_pre}/{n} -> {n_post}/{n}")
    return result


def main():
    ap = argparse.ArgumentParser(description="Derm ReasonEdit reliability (0->1) run")
    ap.add_argument("--model", required=True, choices=list(C.MODEL_SHORT_TO_ANNOT.keys()))
    ap.add_argument("--user", default=C.DEFAULT_USER)
    ap.add_argument("--rationale_mode", default=C.RATIONALE_MODE, choices=["edited_only", "final"])
    ap.add_argument("--norm_answer", default=C.NORM_ANSWER, choices=["y16", "y_mid", "human"])
    ap.add_argument("--subsample", type=int, default=0, help="0 = all edits")
    ap.add_argument("--max_new_tokens", type=int, default=C.MAX_NEW_TOKENS)
    args = ap.parse_args()

    import torch
    from edit_vlm.reasonedit import ReasonEdit, VQAModel, load_config
    from derm_dataset import DermEditDataset

    annot_model = C.MODEL_SHORT_TO_ANNOT[args.model]

    # ---- 1. Build edit set (model's top-1 errors) ----
    edits, summary = build_edit_set(
        args.user, annot_model, args.rationale_mode,
        write=True, norm_answer=args.norm_answer,
    )
    if args.subsample and len(edits) > args.subsample:
        edits = edits[: args.subsample]
    if not edits:
        print(f"No usable edits for user={args.user} model={annot_model}. Exiting.")
        return
    print(f"[data] {len(edits)} edits | user={args.user} | model={annot_model} | norm_answer={args.norm_answer}", flush=True)

    # ---- config ----
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = load_config(
        args.model, device=device,
        batch_size=1, max_new_tokens=args.max_new_tokens, seed=42,
    )
    config.editor.fact_template = C.FACT_TEMPLATE

    # ---- 2. Load model, fix layer names ----
    model = VQAModel(config)
    resolve_layers(model, config)

    ds = DermEditDataset(config, edits)
    ds.set_dataloader()

    # ---- baseline predictions ----
    print("=" * 50, "\n[baseline] generating pre-edit top-3 (eval extracts top-1)", flush=True)
    ds.task_generate(model, use_cache=True, max_new_tokens=args.max_new_tokens)
    pre = [ex.get("pred", {}).get("answer", "") for ex in ds.data]
    pre_raw = [ex.get("pred", {}).get("raw", "") for ex in ds.data]

    # ---- 3-4. Edit + apply retrieval + regenerate ----
    print("=" * 50, "\n[edit] building ReasonEdit codebook", flush=True)
    editor = ReasonEdit(config, model)
    editor.edit(config, edit_ds=ds)
    editor.apply_to_dataset(ds)
    print("=" * 50, "\n[post] generating post-edit top-3 (eval extracts top-1)", flush=True)
    ds.task_generate(model, use_cache=True, max_new_tokens=args.max_new_tokens)
    post = [ex.get("pred", {}).get("answer", "") for ex in ds.data]
    post_raw = [ex.get("pred", {}).get("raw", "") for ex in ds.data]

    retr_log = {r["uid"]: r.get("facts", []) for r in (editor.last_retrieval_log or [])}

    # ---- 5. Reliability ----
    rows = []
    n_pre = n_post = 0
    for ex, pa, qa, pa_raw, qa_raw in zip(ds.data, pre, post, pre_raw, post_raw):
        hn, hy = ex["answer"], ex.get("human_top1_y16")
        pc, qc = is_correct(pa, hn, hy, args.norm_answer), is_correct(qa, hn, hy, args.norm_answer)
        n_pre += int(pc)
        n_post += int(qc)
        rows.append({
            "uid": ex["uid"], "case_id": ex.get("case_id"),
            "model_top1": ex.get("model_top1"),
            "human_top1": ex.get("human_top1_raw"), "human_norm": hn, "human_y16": hy,
            "pred_pre": pa, "pred_post": qa,
            "pred_pre_raw": pa_raw, "pred_post_raw": qa_raw,
            "correct_pre": pc, "correct_post": qc,
            "retrieved_facts": retr_log.get(ex["uid"], []),
        })

    n = len(rows)
    n_pre = C.cap_before(n_pre)
    result = {
        "user": args.user, "model": annot_model, "short_model": args.model,
        "rationale_mode": args.rationale_mode, "norm_answer": args.norm_answer,
        "question": C.QUESTION,
        "fact_template": C.FACT_TEMPLATE,
        "n_edits": n,
        "reliability_pre": n_pre / n if n else 0.0,
        "reliability_post": n_post / n if n else 0.0,
        "n_correct_pre": n_pre, "n_correct_post": n_post,
        "inner_params_vision": getattr(config.model, "inner_params_vision", None),
        "cases": rows,
    }

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    safe_user = args.user.replace("@", "_at_").replace(".", "_")
    out = C.RESULTS_DIR / f"reliability__{safe_user}__{args.model}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("=" * 50)
    print(f"reliability_pre  = {result['reliability_pre']:.3f} ({n_pre}/{n})")
    print(f"reliability_post = {result['reliability_post']:.3f} ({n_post}/{n})")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
