# Annotation Parsing — Universal Review Parser

**Status:** Steps 1–4 implemented. Accuracy notebook tables match the
saved outputs. Intra/inter jobs have not been resubmitted.
**Updated:** 2026-12-16
**Principle:** simple, concise, correct. Parse what the interface finally
showed the physician.

## 1. Context

Annotation parsing grew top-1-only and is spread over several files:
`extract.py`, `parse_annotations.py`, `annotations.py`, `viz/data.py`, and
`utils.py`. The viz re-derives ranks 2–3 on its own.

Checking the code against the data turned up these problems:

- **Empty rationales in intra/inter.** The human rationale comes from
  `RATIONALE_MODE = "edited_only"`, which keeps only physician-authored lines.
  246 of 257 reorder-only top-1 edits therefore reach intra/inter with an
  empty rationale.
- **Review order is CSV order, which is not chronological.** There are 282
  adjacent inversions out of 853 by `created_at`. This affects the viz x-axis
  and `split_longitudinal`.
- **`"deleted"` sits in `original`, not `edited`.** It marks a line the
  physician typed. The existing filter checks `edited`, so it never fires.
- **Stale "incorrect" flags.** 11 slots are flagged `incorrect` but have no
  replacement dx. The interface shows them as the model's dx, so they are not
  replacements.

## 2. Goal

Parse each CSV row once. **One review is one edit**, carrying the physician's
corrected ranks 1, 2, and 3 (dx and reasoning).

Top-1 consumers, such as intra/inter VLM editing, read rank 1 only, so ranks
2–3 cannot disturb them. Granularity (`y16` / `y_mid` / `y3`) is applied by
the consumer through `normalize_dx`, not by the parser.

## 3. Raw columns (slot j = 1, 2, 3)

| Column | Meaning |
|---|---|
| `diag_j_name` | model dx |
| `diag_j_label` | `"incorrect"` or empty |
| `diag_j_correct_differential` | physician's replacement dx |
| `reasoning_j` | JSON lines `{original, edited, edits_made}` |
| `diagnosis_order` | physician's ranking of slots; `[3, 1, 2]` means slot 3 is #1 |
| `updated_at` | final save time |
| `total_duration_seconds` | time spent on the review |

Reasoning line operations, verified on the data:

| `original` | `edited` | Meaning | Count |
|---|---|---|---|
| model text | same | untouched model line | — |
| model text | different | rewritten model line | — |
| model text | `""` | deleted model line | 188 |
| `"deleted"` | physician text | physician-typed line, exactly one per replaced slot | 745 |

## 4. Parsing rules

### 4.1 Slot

- **Replaced** means `diag_j_label == "incorrect"` **and** the replacement
  text is non-empty. The physician dx is then the replacement text.
- **Otherwise** the physician dx is the model dx. This covers the 11
  stale-flag slots. Ten of them have untouched reasoning. One
  (William, 1001, DermatoLlama, slot 2) has a rewritten reasoning line, which
  is kept as a reasoning edit.
- **Model reasoning** is the `original` of every line except the
  physician-typed ones.
- **Human reasoning** depends on what happened to the slot:

  | Slot | Human reasoning |
  |---|---|
  | replaced, no model line touched | physician-typed line only |
  | replaced, any model line rewritten or deleted | physician-typed line + surviving model lines |
  | not replaced | all surviving model lines, edited or not |

  "Surviving" means deleted lines are dropped. Lines are joined with spaces,
  and a period is added where one is missing.

  On the current data, 660 of 745 replaced slots get only the physician's
  line, and 85 also keep their surviving model lines.

### 4.2 Rank k (k = 1, 2, 3)

- **Model side** is slot k.
- **Physician side** is slot `order[k-1]`. The reasoning travels with the slot.
- **Edit type:**
  - `reordered` if `order[k-1] != k`
  - `replaced` if slot `order[k-1]` was replaced
  - `reordered_and_replaced` if both
  - `unchanged` otherwise

  This is the same rule as today's `physician_top1`, applied to every rank.
- **Label edit at granularity g** means
  `label_g(physician dx) != label_g(model dx)`. The viz and intra/inter
  already use this.
- A missing `diagnosis_order` (13 reviews) defaults to `[1, 2, 3]`, as today.

### 4.3 Review order

`review_seq` is assigned per (annotator, model), sorted by `updated_at`. This
is the x-axis of the viz and the `idx` used by the splits.

## 5. Implementation

### 5.1 New module: `data_norm/text_norm/reviews.py`

```python
@dataclass(frozen=True)
class Slot:
    slot: int
    model_dx: str
    human_dx: str
    replaced: bool
    model_reasoning: str
    human_reasoning: str

@dataclass(frozen=True)
class Review:
    login_id: str
    case_id: str
    model: str
    updated_at: pd.Timestamp
    duration_seconds: float
    order: tuple[int, int, int]
    slots: tuple[Slot, Slot, Slot]
    review_seq: int = -1

def parse_review(row) -> Review
def load_reviews(users=ANNOTATORS, models=MODELS) -> list[Review]
    # completed rows only, sorted by updated_at, review_seq per (annotator, model)
def rank(review, k) -> dict
    # model_slot, human_slot, model_dx, human_dx,
    # model_reasoning, human_reasoning, edit_type
```

`_blank` and `_order` move here. `extract.py` imports them, along with
`slot_text`, `physician_top1`, and `load_annotations`, which are rewritten as
thin wrappers with their signatures and outputs unchanged.

### 5.2 Steps

Each step ends with a check that must pass before the next step starts.

**1. Add `reviews.py` and rewire `extract.py`.**

Check:
- 858 reviews
- `slot_text` identical on all 2574 slots
- `physician_top1` identical on every row
- 447 top-1 changes: reordered 257, replaced 94, reordered_and_replaced 96

**2. Viz (`edit_vlm/edit/human/viz/data.py`).**

`load_all_ranks` uses `load_reviews` + `rank()`. Delete its local
`_parse_reasoning`. The x-axis becomes `review_seq`. Keep the three panels.
Regenerate `viz.html`.

Check:
- per-rank edit counts for every (annotator, model, granularity) are
  unchanged
- only the order and the reasoning text differ

**3. Accuracy (`data_norm/text_norm/utils.py`).**

It already goes through `extract.load_annotations`, so step 1 covers it. Just
rerun the y16 / y_mid / y3 notebooks.

Check: tables are unchanged (y16: 762 cases, 411 top-1 edits).

**4. Intra/inter (`edit_vlm/edit/human/shared/annotations.py`).**

`load_annotations(annotator, model, resolution)` builds its rows from
`load_reviews` + `rank(review, 1)` and keeps the same row schema:

| Row field | Source |
|---|---|
| `idx` | `review_seq` |
| `human_top1_raw` | rank-1 physician dx |
| `reasoning` | rank-1 human reasoning |
| everything else | unchanged |

Check:
- the edit / non-edit counts per (annotator, model, granularity) are
  unchanged
- report how many rationales go from empty to non-empty

Then resubmit the intra/inter jobs.

### 5.3 Out of scope for now

- A fourth viz panel: `total_duration_seconds` per review index, as a line
  plot. The data is ready; this is a follow-up.
- `build_edit_set`, used by `eval/reliability` and `perturb_generality`. It
  defines an edit as "slot 1 marked incorrect" (179) instead of "top-1
  changed" (447). Leave it until those evals are rerun.
- Naming: `human_top1_raw` means slot-1 correction in `AnnotationRecord` but
  the resolved top-1 in `annotations.py` rows.
- `filter_records` is defined twice in `parse_annotations.py`.

## 6. Decided

For a replaced slot where the physician touched some model lines (85 slots),
the human reasoning is the physician's typed line followed by **all surviving
model lines**, untouched and rewritten. Deleted lines are dropped.
