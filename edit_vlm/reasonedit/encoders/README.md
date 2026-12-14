# Image Encoders

Standalone vision encoders used as the image half of dual-embedding codebook
keys.  Every encoder subclasses `ImageEncoder` (see `base.py`) and exposes
three things: `encode(images) → [B, dim]`, a `.dim` property, and a `.name`
string.

## Quick start

```python
from edit_vlm.reasonedit.encoders import get_image_encoder

enc = get_image_encoder("panderm", device="cuda:0", pool="cls")
emb = enc.encode(pil_image)          # → torch.Tensor [1, 1024]
```

## Encoder catalogue

### Currently implemented

| Short name         | Class                 | Architecture              | Dim  | Domain         | Training                                                                              | Reference                                                                             |
| ------------------ | --------------------- | ------------------------- | ---- | -------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `dinov2`         | `DINOv2Encoder`     | ViT-L/16                  | 1024 | General vision | Self-supervised (DINOv2) on ImageNet                                                  | [Oquab et al. 2024](https://arxiv.org/abs/2304.07193)                                  |
| `dinov2-small`   | `DINOv2Encoder`     | ViT-S/14                  | 384  | General vision | "                                                                                     | "                                                                                     |
| `dinov2-base`    | `DINOv2Encoder`     | ViT-B/14                  | 768  | General vision | "                                                                                     | "                                                                                     |
| `dinov2-large`   | `DINOv2Encoder`     | ViT-L/14                  | 1024 | General vision | "                                                                                     | "                                                                                     |
| `dinov2-giant`   | `DINOv2Encoder`     | ViT-G/14                  | 1536 | General vision | "                                                                                     | "                                                                                     |
| `panderm`        | `PanDermEncoder`    | ViT-L/16                  | 1024 | Dermatology    | SSL on 2M derm images (4 modalities)                                                  | [Yan et al., Nature Medicine 2025](https://www.nature.com/articles/s41591-025-03747-y) |
| `biomedclip`     | `BiomedCLIPEncoder` | ViT-B/16                  | 512  | Biomedical     | Contrastive on PubMed image-text pairs                                                | [Zhang et al. 2023](https://arxiv.org/abs/2303.00915)                                  |
| `monet`          | `MONETEncoder`      | ViT-L/14 (CLIP)           | 768  | Dermatology    | Contrastive on 105K derm image-text pairs from medical literature                     | [Kim et al., Nature Medicine 2024](https://www.nature.com/articles/s41591-024-02887-x) |
| `dermfm`         | `DermFMEncoder`     | ViT-L/16 (PanDerm + text) | 1024 | Dermatology    | Masked latent modelling (3M images) + multi-aspect contrastive alignment (517K pairs) | [Yan et al. 2026](https://arxiv.org/abs/2602.10624)                                    |
| `dermfm-aligned` | `DermFMEncoder`     | same tower, projected     | 768  | Dermatology    | Same checkpoint. 768-d zero-shot projection instead of the 1024-d pre-head vector     | same                                                                                  |
| `dermatollama-mean_pool` | `DermatoLlamaEncoder` | Mllama ViT (vision tower) | — | Dermatology | Llama-3.2-11B-Vision + DermaVLM LoRA. Mean of patch tokens. | — |
| `dermatollama-last_token` | `DermatoLlamaEncoder` | same tower | — | Dermatology | Same checkpoint. Last sequence token. | — |
| `medgemma-mean_pool` | `MedGemmaEncoder` | SigLIP ViT (vision tower) | — | Medical | google/medgemma-1.5-4b-it. Mean of patch tokens. | — |
| `medgemma-last_token` | `MedGemmaEncoder` | same tower | — | Medical | Same checkpoint. Last sequence token. | — |

### Composite / edited encoders (registered via `edit_encoder`)

| Name pattern                             | Description                                                                                                                                                                 |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `unpredemb-{base}-{objective}`         | Base encoder + LoRA trained with self-supervised objective (jepa / dino / byol)                                                                                             |
| `learny-{base}-{method}-...-{train_y}` | Base encoder + supervised diagnosis edit. The name ends with the training column: `y16`, `y_mid`, or `y3`. Example: `learny-panderm-last_block-infonce-top3dx-y16`. |

`{base}` can be any of: `dinov2`, `panderm`, `biomedclip`, `monet`, `dermfm`.

`monet` resolves to `monet_cls` (projected CLS). Pass `pool="mean"` for
`monet_mean`. `dermfm` is the 1024-d mean-pooled pre-head vector used in the
linear-probe benchmarks. The released tower does not have a separate CLS
readout, so `pool="cls"` and `pool="mean"` return that same vector.

## Benchmark context

Why these five encoders? Performance on published dermatology benchmarks
(ranked by average linear-probe accuracy at 10% labels across HAM10000,
ISIC 2020, PAD-UFES-20, SD-128):

| Encoder                    | Type           | Avg LP@10%      | 40-subclass WF1 | Status             |
| -------------------------- | -------------- | --------------- | --------------- | ------------------ |
| **DermFM-Zero-Open** | Derm VL (SOTA) | **0.749** | —              | Current best       |
| PanDerm                    | Derm SSL       | 0.658           | 64.1%*          | Strong             |
| DINOv2 (ViT-L)             | General SSL    | 0.640           | 68.0%           | Solid baseline     |
| MONET                      | Derm VL        | 0.633           | **69.3%** | Top-3 fine-grained |
| BiomedCLIP                 | Medical VL     | 0.508           | 58.8%           | Weak baseline      |

*PanDerm-Large 40-subclass number (36.7%) from the independent leaderboard is
anomalously low — likely a CLS-token evaluation mismatch; the PanDerm paper's
own evaluations show much stronger results.*

Sources: [DermFM-Zero benchmarks](https://github.com/SiyuanYan1/DermFM-Zero),
[Foundation Model Leaderboard (2026)](https://arxiv.org/abs/2601.12382),
[PanDerm Nature Medicine](https://www.nature.com/articles/s41591-025-03747-y).

### Models evaluated and excluded

| Model                  | Why excluded                                                           |
| ---------------------- | ---------------------------------------------------------------------- |
| Google Derm Foundation | Legacy CNN (ResNet101x3), 6144-d, Keras-based, superseded by MedSigLIP |
| MedSigLIP              | General medical (not derm-specific), requires 448×448 input           |
| DermLIP (ViT-B/16)     | Superseded by DermFM-Zero-Open from the same team                      |
| SwAVDerm               | ResNet-50, surpassed by PanDerm with 33% less training data            |

## Preprocessing

All encoders share a common preprocessing step (`images.py`):

1. **`load_rgb(source)`** — open file or PIL image → RGB, short edge resized to
   256 px.
2. Each encoder then applies its own transform (typically center-crop to 224,
   normalize).

This ensures the same thumbnail is used for both embedding and visualization.

## Pooling

Most ViT encoders support `pool="cls"` (default) or `pool="mean"`:

- **`cls`** — the `[CLS]` token embedding.  Used by PanDerm for linear probing.
- **`mean`** — average of all patch tokens (excluding CLS).

## Adding a new encoder

1. Create `reasonedit/encoders/<name>.py` subclassing `ImageEncoder`.
2. Implement `encode()`, `dim`, and `name`.  Use lazy loading (`_load()`).
3. Register in `__init__.py`:
   - Add to `_IMAGE` dict.
   - Add to `_UNPREDEMB_BASES` if it should work with `unpredemb-` / `learny-` pipelines.
   - Add to `__all__`.
4. Add import + entry to `_BASES` dict in:
   - `edit_encoder/unlearn/encoder.py`
   - `edit_encoder/learn_y/encoder.py`
5. Add a training forward path in `_embed_chunk()` if the encoder's forward
   differs from existing patterns.
6. Update this README.

## Weights

| Encoder          | Weights location                                | Auto-download?                                           |
| ---------------- | ----------------------------------------------- | -------------------------------------------------------- |
| DINOv2           | HuggingFace (`facebook/dinov2-*`)             | ✅ via `transformers`                                  |
| PanDerm          | Google Drive → `encoders/weights/`           | ✅ via `gdown`                                         |
| BiomedCLIP       | HuggingFace (`microsoft/BiomedCLIP-*`)        | ✅ via `open_clip`                                     |
| MONET            | HuggingFace (`suinleelab/monet`)              | ✅ via `transformers`                                  |
| DermFM-Zero-Open | HuggingFace (`redlessone/DermFM-Zero`, gated) | ✅ official fork cloned on first use, then `open_clip` |
| DermatoLlama | HuggingFace (`meta-llama/Llama-3.2-11B-Vision-Instruct` + `DermaVLM/DermatoLLama-full`) | ✅ via `transformers` + `peft` (gated) |
| MedGemma | HuggingFace (`google/medgemma-1.5-4b-it`) | ✅ via `transformers` (gated) |

**MONET** preprocessing is the one shipped with the checkpoint: resize and
center-crop to 224, ImageNet mean and standard deviation. That is not the
OpenAI CLIP normalization.

**DermFM-Zero-Open** requires gated access. Accept the terms at
[huggingface.co/redlessone/DermFM-Zero](https://huggingface.co/redlessone/DermFM-Zero)
and run `huggingface-cli login` before the first call. That call also clones
[SiyuanYan1/DermFM-Zero](https://github.com/SiyuanYan1/DermFM-Zero) into
`reasonedit/encoders/.cache/DermFM-Zero` (code only; the directory is gitignored).
Upstream `open_clip` cannot build this checkpoint, so the clone is imported
under a private module name and does not replace the installed package.

## Licenses

| Encoder          | License         |
| ---------------- | --------------- |
| DINOv2           | Apache 2.0      |
| PanDerm          | CC BY-NC-ND 4.0 |
| BiomedCLIP       | MIT             |
| MONET            | CC BY-NC-SA 4.0 |
| DermFM-Zero-Open | CC BY-NC 4.0    |

All non-commercial licenses restrict use to academic research.
