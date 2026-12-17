# Editing Pretrained Skin Encoders for Diagnostic Geometry

## Goal

Edit pretrained encoder `f()` → `f'() = g(f())` so that nearest-neighbor
retrieval aligns with diagnosis. Measured by **KNN diagnosis consistency**
(fraction of k-NN sharing query's diagnosis, macro-averaged, k = 5/10/20).

## Directions

| Dir                    | Folder            | Supervision allowed                       | Role                                               |
| ---------------------- | ----------------- | ----------------------------------------- | -------------------------------------------------- |
| **Unlearn**      | `unlearn/`      | Spurious labels only (auto-labeled by AI) | Demote non-pathological info                       |
| **Learn Reason** | `learn_reason/` | VLM reasoning (no diagnosis labels)       | Promote pathological info via reasoning            |
| **Learn Y**      | `learn_y/`      | Diagnosis labels                          | Gold ceiling. InfoNCE vs a learnable y16 prototype |

## Shared pipeline

`notebooks/` has one notebook per direction. Each notebook sets `EDITOR`, then trains and evaluates in separate cells:

```python
editor = get_editor(EDITOR)
checkpoint = editor.fit(encoder="panderm", seed=42)
report = editor.apply(checkpoint=checkpoint, encoder="panderm", seed=42)
```

`fit` writes the weights. `apply` scores kNN diagnosis consistency. A new editor is a folder with those two methods. Its direction's `data.py` is the only supervision it may read.

| Direction    | Notebook                             | Editors                                                                       |
| ------------ | ------------------------------------ | ----------------------------------------------------------------------------- |
| Pretrained   | `notebooks/run_embed.ipynb`        | none — frozen `panderm`, `dinov2`, `biomedclip`, `monet`, `dermfm` |
| Unlearn      | `notebooks/run_unlearn.ipynb`      | `residualize_{ols,mlp,inlp,leace}`, `views_{byol,dino,jepa}`              |
| Learn Y      | `notebooks/run_learn_y.ipynb`      | `linear`, `last_block`, `lora8`                                         |
| Learn Reason | `notebooks/run_learn_reason.ipynb` | none yet                                                                      |

- `shared/lora.py` — LoRA on last transformer block
- `shared/eval.py` — KNN diagnosis consistency metric
- `shared/split.py` — one y16-stratified split: 60% train, 20% val, 20% test
- `shared/run.py` — fit, apply, then that metric

---

## Unlearn — baselines

**Constraint:** no diagnosis labels (Y) and no reasoning. Only spurious/
artifact labels (hair, rulers, dark corners, skin tone, etc.) are allowed
— auto-labeled by AI. Finetuning is allowed.

Full literature: `docs/lit/unlearning/denoise_lit_large.xlsx` (4 sheets).

### Representation (post-hoc on frozen embeddings)

| Method                | Reference                        | Mechanism                                          |
| --------------------- | -------------------------------- | -------------------------------------------------- |
|                       |                                  | out artifact-predictive directions                 |
| LEACE                 | Belrose, NeurIPS 2023            | Closed-form linear concept erasure                 |
| R-ClArC + Pattern CAV | Bareeva CVPR-W'24; Pahde ICLR'25 | Concept vector correction with improved directions |
| Obliviator            | Akbari, NeurIPS 2025             | Nonlinear concept erasure                          |
| DIAL                  | Yalavarthi, ICLR 2026            | SAE feature ablation (label-free)                  |
| EXPOSE                | Witte, arXiv 2026                | SAE domain-robust embeddings                       |

### Model (finetune / adapt encoder)

| Method               | Reference              | Mechanism                                                   |
| -------------------- | ---------------------- | ----------------------------------------------------------- |
| Skin Deep Unlearning | Bevan, ICML 2022       | Unlearning heads for artifact attributes                    |
| R2R                  | Pahde, MICCAI 2023     | XAI-guided iterative bias correction (RRR/CDEP/ClArC)       |
| ClArC (A-ClArC)      | Anders                 | Concept-based fine-tuning correction                        |
| Gradient penalty     | Dreyer, AAAI 2024      | Penalize gradient w.r.t. artifact concept directions        |
| CIRCLe               | Pakzad, ECCV-W 2022    | Color-invariant features via color transforms               |
| Spectral Reg         | Ghanooni, NeurIPS 2025 | Suppress spurious spectral features in contrastive learning |
| VICReg               | Bardes                 | Variance-invariance-covariance self-supervised              |

### Image (artifact removal before encoding)

| Method    | Reference              | Mechanism                                 |
| --------- | ---------------------- | ----------------------------------------- |
| DullRazor | Lee, Comp Bio Med 1997 | Classic hair removal                      |
| FastDiME  | Weng, ECCV 2024        | Diffusion counterfactual shortcut removal |

### Metric (reshape distance)

| Method                   | Reference            | Mechanism                                               |
| ------------------------ | -------------------- | ------------------------------------------------------- |
| BendVLM                  | Gerych, NeurIPS 2024 | Test-time debiasing with artifact-labeled reference set |
| Fair Metric (Mukherjee)  | Mukherjee, ICML 2020 | Learn distance ignoring artifact groups                 |
| Conditional Sim Networks | Veit, CVPR 2017      | Aspect-specific subspace masking                        |
