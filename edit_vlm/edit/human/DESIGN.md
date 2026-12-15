# Human-Feedback Editing: Split Design

## Setup

- **5 annotators** reviewed VLM top-3 differentials on dermoscopy cases
- **3 VLMs**: MedGemma, DermatoLlama, GPT-5.3
- **Edit** = annotator changed the top-1 diagnosis (reorder or replacement)
- **Non-edit** = annotator left top-1 unchanged
- Edits and non-edits are ordered by annotation sequence index

## Label resolution

Each edit is scored at a chosen resolution:

| Resolution | Classes | Meaning |
|---|---|---|
| `y16` | 16 | MIDAS diagnosis taxonomy |
| `y_mid` | 5 | Morphologic groups (Melanocytic, BCC, Squamous neoplasia, Benign keratosis, Other) |
| `y3` | 3 | Malignant / benign / other |

An edit **counts at a resolution** only if model label ≠ human label at that grain.
(A y16 edit within the same y_mid group is not a y_mid edit.)

## Two evaluation scopes

### Intra-individual

One annotator at a time. Each (annotator × VLM × resolution) is an independent experiment.

### Inter-individual

Pool all annotators for a given (VLM × resolution).
Drop cases where annotators disagree on the corrected label → conflict-free edit set.

## Split strategy: stratified-temporal

Split the **edit stream** into an editing set (used to edit the VLM) and held-out
sets (used to evaluate the edit).

Within each corrected-label stratum, take the **first p%** of edits
(by annotation order). This ensures every label class is proportionally
represented while preserving the temporal property that the edit set comes
from the annotator's earlier work.

```
per label stratum:  first p% (temporal) → edit set
                    remaining           → OOD generality

non-edits with idx ≤ max edit_set idx   → locality
non-edits with idx > max edit_set idx   → OOD locality
```

**Why**: pure temporal can give a lopsided codebook if early annotations
cluster on one label. Stratified-temporal avoids this while still simulating
deployment order.

## Evaluation metrics

After editing the VLM with the edit set, we evaluate:

| Metric | Data source | Question |
|---|---|---|
| **Reliability** | Edit set | Does the VLM now produce the corrected answer? |
| **Text generality** | Edit set (paraphrased) | Same with rephrased questions? |
| **Image generality** | Edit set (augmented) | Same with perturbed images? |
| **OOD generality** | Held-out edits | Does the fix transfer to unseen errors? |
| **Locality** | Non-edits (in-distribution) | Are correct answers preserved? |
| **OOD locality** | Held-out non-edits | Are future correct answers preserved? |

## p% grid

Default sweep: p ∈ {10, 25, 50, 75, 90}.

## Directory layout

```
results/human_edit/
  intra/{annotator}/{split}_{resolution}/{model}/p{p}/b{draw}/
  inter/pooled/{split}_{resolution}/{model}/p{p}/b{draw}/
```
