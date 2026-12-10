# Image editors — lesion crop for retrieval

## Goal

Input a dermoscopy image, output a **bounding box** around the lesion
(or around pathological structures within the lesion).
The box is square-cropped from the original image, encoded by the frozen
PanDerm encoder, and scored by kNN retrieval.

The question we answer: **does focusing the encoder on the lesion
region improve diagnosis-consistent retrieval?**

## Pipeline

```
dermoscopy image
  → 512-px thumbnail
  → editor.detect()  →  (x, y, w, h) on thumbnail
  → square-crop from full-res original
  → frozen PanDerm ViT-L/16  →  1024-d embedding
  → kNN retrieval  →  P@K, R@K, MAP@R
```

## Editors (simplest → most complex)

| short name | mode | method | skin-specific? | weights |
|---|---|---|---|---|
| `image_center` | `center` | Fixed center-quarter crop. No model. | — | none |
| `image_yolo_lesion` | `yolo_lesion` | YOLO26s-seg fine-tuned on ISIC 2018. Outputs box directly. | ✅ | [HF](https://huggingface.co/christiankhoury05/lesion-segmentation-model-1) 23 MB |
| `image_vlm_crop` | `vlm_crop` | VLM few-shot prompt → box. Iterative refinement. Model-swappable. | ❌ | API (gpt54 / opus48 / gpt53) |
| `image_panderm_seg` | `panderm_seg` | PanDerm ViT patch energy → saliency mask → box. | ✅ | PanDerm (already on disk) |
| `image_sam` | `sam` | SAM ViT-B, center-point prompt → mask → box. | ❌ | [HF](https://huggingface.co/facebook/sam-vit-base) 375 MB |
| `image_skinsam` | `skinsam` | SAM mask decoder fine-tuned on ISIC+PH2. Center-point prompt. | ✅ | [HF](https://huggingface.co/ahishamm/skinsam) 375 MB |
| `image_cgmedsam` | `cgmedsam` | CG-MedSAM: OpenCV auto-box → contrast-gated MedSAM mask → box. | ✅ | [HF](https://huggingface.co/raju-ai/CG-MedSAM) 375 MB |
| `image_malvil` | `malvil` | MaLViL: Vision-LSTM decoder on PVTv2-B2, trained on ISIC 2018. Mask → box. | ✅ | [HF](https://huggingface.co/afshinbigboy/MaLViL) 143 MB |

## How each editor works

### `center` — no-model baseline
Crop the center half-width × half-height (1/4 area).
Tests whether *any* crop helps, even a dumb one.

### `yolo_lesion` — direct object detection
YOLO26s-seg (11.4M params) trained on ISIC 2018 Task 1.
Runs on the full-res image at 640px, returns a bounding box and
confidence score. The box is rescaled to thumbnail coordinates.
Dice 0.887 on ISIC 2018 test set. Fast, no prompt needed.

### `vlm_crop` — VLM few-shot
Sends the 512 thumbnail + text prompt to a VLM (GPT-4V, Claude, etc.).
The VLM returns pixel coordinates. Iterative refinement redraws the box
and asks the VLM to adjust (up to 3 rounds). Model-swappable.

### `panderm_seg` — encoder saliency
Forward the thumbnail through the same PanDerm ViT-L/16 used for
encoding. Collect per-patch energy (deviation from mean CLS).
Threshold the 14×14 energy map → binary mask → bbox.

### `sam` — generic SAM
SAM ViT-B (`facebook/sam-vit-base`) from HuggingFace transformers.
Prompted at the thumbnail center. Returns 3 masks; we pick the
smallest plausible mask (< 30% of frame, IoU > 0).

### `skinsam` — skin-fine-tuned SAM
Same architecture and pipeline as `sam`, but the mask decoder was
fine-tuned on ISIC 2018 + PH2 (`ahishamm/skinsam`).

### `cgmedsam` — contrast-gated MedSAM
Two-stage: (1) OpenCV Otsu + contour detection → initial box,
(2) CG-MedSAM forward with contrast-gated adapter → refined mask → box.
The gate adapts to skin tone (CIE ΔE*ab contrast).
Dice 0.964 on ISIC 2018 validation.

### `malvil` — Vision-LSTM segmentation (MICCAI 2026)
MaLViL (MICCAI 2026): PVTv2-B2 encoder + Vision-LSTM decoder.
Input: 224×224 RGB, min-max normalised to [0, 1].
Forward pass → 2-class logits → argmax → binary mask → `bbox_from_mask`.
Dice 0.911 on ISIC 2018 test set. 143 MB weights (auto-download).
Loaded directly from cached torch.hub repo (bypasses `torch.hub.load`).

## Running

```bash
# try notebook (2 images, visual check)
# each editor has: <editor>/try.ipynb

# full ablation (all images, kNN table)
# edit_encoder/notebooks/run_unlearn_image.ipynb
```

## Dependencies

All editors need the `dermedit` conda environment.
Additional per-editor:
- `yolo_lesion`: `pip install ultralytics` (auto-downloads 23 MB weights)
- `sam`, `skinsam`: `pip install transformers` (auto-downloads ~375 MB weights)
- `cgmedsam`: `pip install segment-anything opencv-python-headless` + vendor repo
- `malvil`: `pip install timm einops scipy` (auto-downloads 143 MB weights + torch.hub repo)
- `vlm_crop`: API keys for the chosen VLM
