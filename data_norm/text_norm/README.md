# data\_norm/text\_norm — Accuracy scoring

Annotation parsing and ground truth now live in
`data_norm/data_engineering/` (`annotations.py`, `midas.py`, `taxonomy.py`).
This folder keeps `utils.py`, `llm_judge.py`, and `soft_normalize.ipynb`.
The sections below still name the old modules until this folder's imports
are updated.

## 1. Annotation parsing (`reviews.py`)

`reviews.py` is the universal parser for `annotations_exports.csv`. It reads
each row once and produces a structured review. All downstream code uses it.

### What one row means

One physician reviews one model's 3-slot differential for one lesion.

```
CSV row
├── diag_{1,2,3}_name                model's original diagnoses
├── diag_{1,2,3}_label               "incorrect" or empty
├── diag_{1,2,3}_correct_differential   physician's replacement dx
├── reasoning_{1,2,3}                JSON: [{original, edited, edits_made}, ...]
├── diagnosis_order                  physician's ranking, e.g. [3, 1, 2]
├── updated_at                       final save time
└── total_duration_seconds           time spent
```

### How a slot is parsed

A slot is **replaced** when it is flagged incorrect *and* a replacement
diagnosis was typed. Otherwise the diagnosis stays as the model's.

Reasoning lines per slot:

| `original` | `edited` | Meaning |
|---|---|---|
| model text | same | untouched |
| model text | different text | rewritten |
| model text | `""` | deleted by physician |
| `"deleted"` | physician text | typed by physician (one per replaced slot) |

Human reasoning of a slot:

| Situation | Human reasoning |
|---|---|
| replaced, no model line touched | physician's typed line only |
| replaced, any model line rewritten or deleted | typed line + surviving model lines |
| not replaced | all surviving model lines |

"Surviving" means deleted lines are dropped. Each line ends with a period.

### How a rank is read

Model rank k = slot k. Physician rank k = slot `order[k-1]`. Reasoning
travels with the slot.

```python
from reviews import load_reviews, rank

reviews = load_reviews(rows)        # sorted by updated_at per (annotator, model)
pair = rank(review, 1)              # compare model rank 1 vs physician rank 1
pair["model_dx"]                    # model's diagnosis at slot 1
pair["human_dx"]                    # physician's diagnosis (from promoted slot)
pair["edit_type"]                   # unchanged | reordered | replaced | reordered_and_replaced
pair["model_reasoning"]             # model's reasoning at slot 1
pair["human_reasoning"]             # physician's reasoning from promoted slot
```

Edit type at rank k:
- `reordered` — physician moved a different slot to this rank
- `replaced` — the slot at this rank had its diagnosis replaced
- `reordered_and_replaced` — both
- `unchanged` — neither

### Granularity is applied by the consumer

`normalize_dx(text)` gives `y16`, `y_mid`, `y3`. A rank counts as a label
edit at granularity g when `label_g(physician dx) != label_g(model dx)`.

## 2. Backward-compatible wrappers (`extract.py`)

`extract.py` delegates to `reviews.py` and keeps its old API:

| Function | Returns |
|---|---|
| `slot_text(row, slot)` | final diagnosis text in slot |
| `physician_top1(row)` | `(text, slot, edit_type)` for rank 1 |
| `load_annotations(...)` | DataFrame with `physician_top1`, `edit_type`, `changed`, etc. |

## 3. Normalization (`normalize_dx.py`)

Free-text diagnoses are mapped to `y16` by rule-based normalization
(72 substring → class rules) in
`edit_vlm/edit/shared/data_engineering/normalize_dx.py`.

- `y16` → 16-class MIDAS. `y_mid` → 6-class morphologic grouping. `y3` →
  malignant / benign / other. **All derived from y16; the parquet's native
  y3 column is never used** (it mis-labels Actinic Keratosis as malignant
  and SEM classes as other). `midas.py` strips `y3` and `text_y3` from the
  parquet on first load to prevent accidental use.
- Lenient scoring: when the rule disagrees with MIDAS pathology, GPT-5.4
  judges the free text (`soft_normalize.ipynb` → `llm_judgments.json`).

## 4. Accuracy scoring (`utils.py`)

Scores physician top-1 against MIDAS ground truth at y16, y_mid, and y3.

| Function | Granularity | Cases |
|---|---|---|
| `load_cases()` | y16 | 762 cases, 411 top-1 edits |
| `load_cases_y_mid()` | y_mid | 762 cases, 411 top-1 edits |
| `load_cases_y3()` | y3 | 765 cases, 413 top-1 edits |

y3 has 3 extra cases from one lesion (326) whose images disagree at y16
(Other Benign vs Melanocytic Nevus) but agree at y3 (both benign).

## 5. Files

| File | Role |
|---|---|
| `reviews.py` | Universal annotation parser: `parse_review`, `load_reviews`, `rank` |
| `extract.py` | Backward-compatible wrappers around `reviews.py` |
| `utils.py` | Accuracy tables (strict / lenient, by model / annotator / edit type) |
| `gt.py` | MIDAS ground truth keyed by `case_id` |
| `llm_judge.py` | GPT-5.4 soft-match judge |
| `soft_normalize.ipynb` | Produces `llm_judgments.json` |

## 6. Inputs

From `edit_vlm/edit/shared/config.py`:

- `data/annotations_exports.csv`
- `data/include_users.json` (5 annotators)
- `data/data_share/midas_share.parquet`, `case_mapping.parquet` (ground truth)

Models: DermatoLlama, GPT-5.3, MedGemma.
