# Unlearn — Demote Unpredictive Information

Remove spurious (non-diagnostic) information from pretrained embeddings while
preserving diagnostic signal. **No diagnostic labels (Y) are used by any
method here** — they are only used at evaluation time (kNN diagnosis
consistency).

## 1. Embedding Residualization (`residualize/`)

Uses the spurious label matrix from `label_spurious/`
(`ai_labels/spurious_labels_*.csv`): one row per image, one column per
spurious attribute (ruler, hair, dermoscope border, …).

**Idea.** Regress the pretrained embedding **z** on the spurious label vector
**s** and keep the residual as the edited embedding:

    ẑ = W · s          (what the artifacts explain)
    r = z − ẑ          (what remains — the edited embedding)

The simplest instantiation is OLS (closed-form, no GPU, no training loop),
but the same interface supports richer regressors — a nonlinear MLP, kernel
regression, iterative null-space projection (INLP), or LEACE — by swapping
only the regression step while consuming the same spurious label CSV.

## 2. View-Agreement Adapter (this folder)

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

`views.py` builds altered views. `objectives.py` has I-JEPA, DINO, BYOL.
LoRA is in `edit_encoder/shared/lora.py`. `train.py` fits the adapter.
`encoder.py` loads it. `eval.py` scores kNN diagnosis consistency.

Interactive GPU: `notebooks/run.ipynb` (kernel `dermedit`).

```bash
cd derm_vlm_edit
python -m edit_encoder.unlearn.train --encoder dinov2 --objective byol
python -m edit_encoder.unlearn.eval  --encoder dinov2 --objective byol
python -m edit_encoder.unlearn.run   --encoder panderm --objective byol
```

Checkpoint: `edit_encoder/unlearn/ckpts/{encoder}_{objective}.pt`.
Encoder name for the registry: `unpredemb-{encoder}-{objective}`.
