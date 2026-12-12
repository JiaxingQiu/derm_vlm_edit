# Ground-Truth Edit Experiment

Use each VLM's own prediction errors (top-1 ≠ MIDAS `y16`) as edits instead of human corrections. This isolates ReasonEdit's editing ability from annotator noise.

## How it works

1. Read each model's saved predictions on combined images.
2. Split into **errors** (top-1 ≠ y16) and **correct** (top-1 = y16).
3. Sample **p%** of errors as the codebook. The rest are held out.
4. Build the codebook and evaluate the same metrics as the human-edit runs, except plain locality.
5. Repeat for **b = 3** random draws (seeds 42, 43, 44). Report mean ± std.
6. Sweep **p ∈ {10, 25, 50, 75, 90}**.

No human annotations are read. The fact template is answer-only:
`New Fact: The top 1 most likely differential is {y16}.`

## Configuration

PanDerm encoder, derm scaler, dscope retrieval key, `standalone_dual`, reject percentile 10. Generation uses the combined image.

## Metrics

| Metric              | Evaluated on                               |
| ------------------- | ------------------------------------------ |
| Reliability         | Sampled errors (should now match y16)      |
| Text generality     | Same, with rephrased question              |
| Image generality    | Same, with perturbed image                 |
| OOD generality      | Held-out errors that become correct        |
| OOD locality        | Correct cases that stay correct            |
| OOD accuracy before | Held-out pool before editing               |
| OOD accuracy after  | Held-out pool after editing                |

Plain locality is not reported. It scores the same correct cases as OOD locality, against the live pre-edit answer instead of the label. The locality JSON is still written to `perturb/`.

## Results

```
results/gt_edit/dermfm_dscope_dscope_ymid_img_yolo_lesion_auto25/{model}/p{p}/b{draw}/
```

Finished draws are skipped on resubmit. View results with [`notebooks/gt_edit.ipynb`](../../notebooks/gt_edit.ipynb) or `python aggregate.py`.

## Submit

```bash
cd derm_vlm_edit/jobs/gt_edit
for p in 10 25 50 75 90; do
  sbatch run_hartvigsen.sbatch medgemma $p \
    --image-encoder dermfm --lang-scaler 0 --crop yolo_lesion \
    --reject-mode auto --tune-reject-every 25 --split ymid
  sbatch run_cama.sbatch dermatollama $p \
    --image-encoder dermfm --lang-scaler 0 --crop yolo_lesion \
    --reject-mode auto --tune-reject-every 25 --split ymid
done
```

Add `--n-draws 10` on a line to increase draws beyond the default 3.

## Known limitation

Six y16 class names (Other Benign, Melanocytic Lesion, Non-neoplastic, Other Malignant, Melanocytic Tumor, Unknown) don't round-trip through the normalizer. ~190 errors per model carry these labels and can't score as correct even when the edit is applied.
