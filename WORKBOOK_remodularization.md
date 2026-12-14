# Workbook: Repo Reorganization

## Principle

Three kinds of editing (image, encoder, VLM) share two data-engineering
modules (text normalization and image normalization). Each editing kind
has its own edit logic and its own eval protocol. Notebooks and viz are
run infrastructure, not editing logic. The folder tree should reflect
these boundaries.

---

## Current layout → target layout

### Current

```
derm_vlm_edit/
  data/                        Symlinks: annotations, images, MIDAS tables
  data_norm/                   Text normalization (y16, y_mid, y3)
  reasonedit/                  ReasonEdit core: editor, VQA, encoders, auto scaler
  editing/                     VLM editing + eval (perturb gen, OOD gen, reliability)
    shared/                    Config, data engineering, retrieval images
    eval/                      Combined eval runner
    gt_edit/                   Ground-truth y16 edits
    perturb_generality/        Reliability + text gen + image gen + locality
    ood_generality/            OOD generality
    reliability/               Standalone reliability
  edit_encoder/                Encoder editing: unlearn, learn_y, learn_reason
    shared/                    Encoder eval, splits, data
    unlearn/                   Spurious-invariance training (views, label_spurious)
    learn_y/                   Supervised diagnosis editing
    learn_reason/              VLM-reasoning editing
  edit_image/                  Counterfactual image transforms (manual.py)
  viz/                         Embedding viz server + interactive editor panel
  notebooks/                   Report notebooks
  jobs/                        Slurm sbatch launchers
  results/                     Saved JSON metrics
```

### Target

```
derm_vlm_edit/
  data/                            (unchanged — symlinks, images, MIDAS)

  data_norm/
    text_norm/                     ← data_norm/ (was eng/text_norm/)
    image_norm/                    Universal image preprocessing (load_rgb, resize, normalize)

  edit_image/                        Counterfactual image generation (Editor, ComposeConfig, manual.py)
    edit/                          (later: generative image editors: DermaFlux, DiDGen, LesionGen)
    eval/                          (empty — future image-generation eval protocol)

  edit_encoder/
    edit/                          ← edit_encoder/{unlearn, learn_y, learn_reason, shared}
    eval/                          (empty — future: move encoder eval here)

  edit_vlm/
    edit/                          ← editing/gt_edit/, editing/shared/
    eval/                          ← editing/{perturb_generality, ood_generality, reliability, eval}
    reasonedit/                    ← reasonedit/ (the editor used by edit_vlm)

  run/
    notebooks/                     ← notebooks/
    viz/                           ← viz/
    jobs/                          ← jobs/

  results/                         (unchanged — saved JSON metrics)
```

---

## What goes where: mapping table

| Current path | Target path | Notes |
|---|---|---|
| `data_norm/` | `eng/text_norm/` | Rename only |
| `edit_image/` | `edit_image/` | Editor, ComposeConfig, manual.py, presets (stays here) |
| `edit_encoder/unlearn/` | `edit_encoder/edit/unlearn/` | Nest under edit/ |
| `edit_encoder/learn_y/` | `edit_encoder/edit/learn_y/` | Nest under edit/ |
| `edit_encoder/learn_reason/` | `edit_encoder/edit/learn_reason/` | Nest under edit/ |
| `edit_encoder/shared/` | `edit_encoder/edit/shared/` | Encoder eval splits, data |
| `edit_encoder/notebooks/` | `run/notebooks/` or `edit_encoder/edit/notebooks/` | TBD |
| `edit_encoder/eval/` | `edit_encoder/eval/` | Empty placeholder for now |
| `editing/shared/` | `edit_vlm/edit/shared/` | Config, data engineering, retrieval images |
| `editing/gt_edit/` | `edit_vlm/edit/gt_edit/` | Ground-truth y16 edits |
| `editing/eval/` | `edit_vlm/eval/` | Combined eval runner |
| `editing/perturb_generality/` | `edit_vlm/eval/perturb_generality/` | Image gen, text gen, reliability, locality |
| `editing/ood_generality/` | `edit_vlm/eval/ood_generality/` | OOD generality |
| `editing/reliability/` | `edit_vlm/eval/reliability/` | Standalone reliability |
| `reasonedit/` | `edit_vlm/reasonedit/` | ReasonEdit core (editor, VQA, encoders, auto scaler) |
| `viz/` | `run/viz/` | Embedding viz server |
| `notebooks/` | `run/notebooks/` | Report notebooks |
| `jobs/` | `run/jobs/` | Slurm launchers |
| `results/` | `results/` | Unchanged |

---

## Dependency graph (target)

```
data_norm/text_norm   data_norm/image_norm          (shared data engineering — no cross-deps)
      ↑                   ↑
      |     ┌─────────────┼─────────────────┐
      |     |             |                 |
edit_vlm/  edit_encoder/  edit_image/     run/     (edit_image = counterfactual pipeline)
      |                                     |
      └──── edit_vlm/reasonedit ────────────┘
```

- `eng/` modules depend on nothing inside the repo (only external packages).
- `edit_vlm/`, `edit_encoder/`, `edit_image/` depend on `eng/` only.
- `edit_vlm/reasonedit/` is the editor; `edit_vlm/edit/` and `edit_vlm/eval/` use it.
- `run/` (viz, notebooks, jobs) depends on everything above.

---

## Migration plan

### Priority 1: Move files, fix imports, verify viz

The goal is a working repo in the new layout. No logic changes.

**Step 1: Create the skeleton**

```
mkdir -p eng/text_norm eng/image_norm
mkdir -p edit_image/edit edit_image/eval
mkdir -p edit_encoder/edit edit_encoder/eval
mkdir -p edit_vlm/edit edit_vlm/eval edit_vlm/reasonedit
mkdir -p run/notebooks run/viz run/jobs
```

**Step 2: Move `eng/` (shared data engineering)**

| Move | From → To |
|------|-----------|
| Text norm | `data_norm/*` → `eng/text_norm/` |
| Image norm | `eng/image_norm/` = future global resize/normalize (empty for now) |

`edit_image/` keeps the counterfactual pipeline (Editor, ComposeConfig, manual.py).
`eng/image_norm/` is reserved for standard image engineering (resize, normalize, format).

**Step 3: Move `edit_vlm/`**

| Move | From → To |
|------|-----------|
| ReasonEdit | `reasonedit/*` → `edit_vlm/reasonedit/` |
| Edit shared | `editing/shared/*` → `edit_vlm/edit/shared/` |
| GT edit | `editing/gt_edit/*` → `edit_vlm/edit/gt_edit/` |
| Eval runner | `editing/eval/*` → `edit_vlm/eval/` |
| Perturb gen | `editing/perturb_generality/*` → `edit_vlm/eval/perturb_generality/` |
| OOD gen | `editing/ood_generality/*` → `edit_vlm/eval/ood_generality/` |
| Reliability | `editing/reliability/*` → `edit_vlm/eval/reliability/` |

**Step 4: Move `edit_encoder/`**

| Move | From → To |
|------|-----------|
| Unlearn | `edit_encoder/unlearn/` → `edit_encoder/edit/unlearn/` |
| Learn Y | `edit_encoder/learn_y/` → `edit_encoder/edit/learn_y/` |
| Learn reason | `edit_encoder/learn_reason/` → `edit_encoder/edit/learn_reason/` |
| Shared | `edit_encoder/shared/` → `edit_encoder/edit/shared/` |

**Step 5: Move `run/`**

| Move | From → To |
|------|-----------|
| Viz | `viz/*` → `run/viz/` |
| Notebooks | `notebooks/*` → `run/notebooks/` |
| Jobs | `jobs/*` → `run/jobs/` |

**Step 6: Fix every `sys.path` and import**

The repo uses `sys.path.insert` extensively (not package imports). Each
file that manipulates `sys.path` needs its path constants updated. This
is the bulk of the work. Strategy:

1. `grep -r "sys.path" --include="*.py"` → update each one
2. `grep -r "from edit_image\|from editing\|from reasonedit\|from data_norm"` → update
3. Run viz end-to-end: start the server, load a view, apply artifacts, re-embed

**Step 7: Verify viz works**

The viz demo is the immediate deliverable. After the move:

```bash
cd run/viz && python app.py
```

Confirm: load view, apply spurious artifacts, re-embed, all pages render.

### Priority 2: Implement each folder's improvements (one by one)

| Folder | Next work |
|--------|-----------|
| `edit_image/` | ComposeConfig presets, crop as artifact, delete perturb.py ✅ |
| `edit_vlm/eval/` | Composed spurious image generality (already in progress) |
| `edit_encoder/edit/unlearn/` | Wire dscope border + ruler into views |
| `edit_image/edit/` | DermaFlux/DiDGen/LesionGen wrappers |
| `edit_image/eval/` | Image generation quality metrics |
| `edit_encoder/eval/` | Extract encoder eval from current scattered locations |

---

## Open questions

- [ ] Should `edit_encoder/` direction notebooks stay in `edit_encoder/edit/*/notebooks/`
  or move to `run/notebooks/`? They are tightly coupled to the editor code.
- [ ] `edit_image/edit/` currently only has the manual editor. The generative
  editors (DermaFlux, DiDGen, LesionGen) are future. Should the folder
  stay empty until then, or keep manual.py there too (separate from
  `eng/image_norm/manual.py`)?
- [ ] `results/` stays flat at the repo root. Should it gain sub-folders
  mirroring `edit_vlm/`, `edit_encoder/`, `edit_image/`?
- [ ] `data/` stays at the root. It is gitignored symlinks. No change needed.

---

## Status

- [x] Backup branch `pre_reorganize` at `523dc92`
- [x] Step 1: Create skeleton directories
- [x] Step 2: Move `eng/` (text_norm, image_norm)
- [x] Step 3: Move `edit_vlm/` (reasonedit, editing)
- [x] Step 4: Move `edit_encoder/` (nest under edit/)
- [x] Step 5: Move `run/` (viz, notebooks, jobs)
- [x] Step 6: Fix sys.path and imports
- [x] Step 7: Viz module imports and resolves the repo, viz, and shared paths
- [ ] Restart the viz server from `run/viz/interface/app.py` and click through a view
