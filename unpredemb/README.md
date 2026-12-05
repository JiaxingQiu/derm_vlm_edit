# UnpredEmb

Demote unpredictable information in pretrained image-encoder embeddings.

## Motivation

Pretrained encoders (PanDerm, DINOv2, BiomedCLIP) produce embeddings dominated by unpredictable information such as lighting, color temperature, blur, and framing. Cropping or re-tinting a dermoscopy image can move its embedding far (see `viz/interface`).

## Idea

Train a LoRA on the last block of a frozen pretrained encoder so that views of the same image, differing only in unpredictable information, embed close together. No labels or reasoning are used. `α = 0` is the original encoder; `α = 1` is the tuned one.

## Views (per dermoscopy image)

- Color temperature: 6 shifts
- Crops: a 4×4 grid, all 2×2 windows (9) and all 3×3 windows (4)
- Hair: 2 light copies and 2 dense copies, thin dark strands
- Purple markers: 2 copies, six ink scribbles around the lesion

Blur and brightness stay in the code. Their copy lists are empty, so they add no views. Crops already change how much of the dermoscope border is visible.

## Objectives (ablatable)

| Objective | Reference | Core mechanism |
|---|---|---|
| I-JEPA | Assran et al., CVPR 2023 | Predict target-view embeddings from a context view in latent space |
| DINO | Caron et al., ICCV 2021 | Self-distillation with an EMA teacher and centering/sharpening |
| BYOL | Grill et al., NeurIPS 2020 | Online predictor regresses an EMA target, with stop-gradient |

## Setup

- Data: 100 MIDAS dermoscopy images to train, 50 to validate, fixed seed. Both are excluded from kNN eval. Each epoch reports training and validation loss.
- Trainable: LoRA on the attention projections of the last block; the base encoder stays frozen
- Output: a small adapter, loaded as an additional encoder option (`α = 0` before, `α = 1` after)

## Evaluation

kNN diagnosis consistency, before and after, on the same images. For each query, the fraction of its L2 nearest neighbors that share its diagnosis, at k = 5, 10, 20, macro-averaged over diagnoses. Training and validation images are excluded. Default is all remaining images; a fixed-seed subsample is optional.

## Code

`views.py` builds the altered views. `objectives.py` is I-JEPA, DINO, or BYOL. `lora.py` trains `W + α·BA` on the last block's attention projections. `train.py` fits that adapter. `encoder.py` loads it. `eval.py` scores kNN diagnosis consistency at `α = 0` and `α = 1`.

Run it from `unpredemb/run.ipynb` (kernel `dermedit`), or from the shell:

```bash
cd derm_vlm_edit
python -m unpredemb.train --encoder dinov2 --objective byol
python -m unpredemb.eval --encoder dinov2 --objective byol
python -m unpredemb.eval --encoder dinov2 --objective byol --subsample 200
```

`--objective` is `jepa`, `dino`, or `byol`. The checkpoint is `unpredemb/checkpoints/{encoder}_{objective}.pt`. The encoder name is `unpredemb-{encoder}-{objective}`. Add that name to `ENCODERS` in `viz/utils/embed.py` to use it in the interface.

## Next

Use predictive signal (label pairs, reasoning pairs) to shape the embedding.
