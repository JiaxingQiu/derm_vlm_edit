# Unlearn — Demote Unpredictive Information

Remove spurious (non-diagnostic) information from pretrained embeddings while
preserving diagnostic signal. **No diagnostic labels (Y) are used by any
method here** — they are only used at evaluation time (kNN diagnosis
consistency).

## Editors (`editors/`)

Each editor is its own folder under `editors/`. None of them trains on
diagnostic labels. Later editors are new subfolders. `data.py` loads the
image table and, for label-based editors, the spurious matrix
`label_spurious/ai_labels/spurious_labels_*.csv`.

### Embedding residualization (`editors/residualize/`)

The editor name is `residualize_{method}`:

| Name | Removal |
|---|---|
| `residualize_ols` | Subtract a linear prediction of **z** from **s** |
| `residualize_mlp` | Subtract a small network's prediction of **z** from **s** |
| `residualize_inlp` | Project out embedding directions that predict **s** |
| `residualize_leace` | Closed-form linear erasure of **s** |

All four read the same spurious-label CSV and keep the residual as the edited embedding.

### View-agreement adapter (`editors/views/`)

The editor name is `views_{objective}`: `views_byol`, `views_dino`, `views_jepa`.

Does not use spurious labels — only synthetic augmentations.

Train a LoRA on the last block of a frozen pretrained encoder so that views
of the same image, differing only in non-pathological perturbations, embed
close together. `α = 0` is the original encoder; `α = 1` is the tuned one.

## Views (composed random sampling)

Each view is a composition of independent random choices:
temperature shift → crop → synthetic hair → purple markers.

## Objectives (ablatable)

| Objective | Reference | Core mechanism |
|---|---|---|
| I-JEPA | Assran et al., CVPR 2023 | Predict target-view embeddings from a context view |
| DINO | Caron et al., ICCV 2021 | Self-distillation with EMA teacher |
| BYOL | Grill et al., NeurIPS 2020 | Online predictor regresses EMA target |

## Code

`editors/residualize/` is `residualize_ols`, `residualize_mlp`, `residualize_inlp`, and `residualize_leace`.
`editors/views/` is `views_byol`, `views_dino`, and `views_jepa`.
`data.py` loads image paths and the spurious-label CSV.

Interactive GPU: `edit_encoder/notebooks/run_unlearn.ipynb` (kernel `dermedit`).
Set `EDITOR` to one of those names.

```bash
cd derm_vlm_edit
python -m edit_encoder.edit.unlearn.train --encoder dinov2 --objective byol
python -m edit_encoder.edit.unlearn.eval  --encoder dinov2 --objective byol
python -m edit_encoder.edit.unlearn.run   --encoder panderm --objective byol
```

View-agreement checkpoint: `edit_encoder/unlearn/ckpts/{encoder}_{objective}.pt`.
Registry name: `unpredemb-{encoder}-{objective}`.
Residual checkpoint: `edit_encoder/.cache/unlearn/residualize_{method}-{encoder}/eraser.npz`.
