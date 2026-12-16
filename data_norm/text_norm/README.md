# data\_norm — Physician-edit accuracy against MIDAS ground truth

Score each physician's top-1 diagnosis against the 16-class MIDAS `y16` label.

## Normalization

Free-text diagnoses (from physicians and models) are mapped to `y16` by
`edit_vlm/edit/shared/data_engineering/normalize_dx.py` — a hand-curated,
rule-based normalizer (72 substring → class rules).  Design choices:

- **No "or" splitting.** "Inflamed or irritated SK" is one diagnosis, not a
  differential.  Only "vs", "/", and "," mark differentials.
- **First-match wins.** More specific rules (e.g. "lichen planus-like
  keratosis" → Seborrheic Keratosis) precede general ones ("lichen planus" →
  Non-neoplastic).
- **Abbreviation & typo expansion** before rule matching (e.g. SSC → SCC,
  deratofibroma → dermatofibroma).
- **Lenient scoring.** When the rule-based `y16` disagrees with MIDAS
  pathology, GPT-5.4 decides whether the free text is a clinically reasonable
  name for the pathology class (`soft_normalize.ipynb`).
- **y3.** The same y16 label collapses through `Y16_TO_Y3` into malignant,
  benign, or other. Unmapped text stays unscored.
- **y_mid.** The same y16 label collapses through `Y16_TO_Y_MID` into the
  5-class morphological grouping documented in
  `edit_vlm/edit/shared/data_engineering/README.md`. Unmapped text stays unscored.

## Files

| File | Role |
|---|---|
| `soft_normalize.ipynb` | **Interactive notebook** — run this to inspect and produce the CSV |
| `gt.py` | Load MIDAS ground-truth `y16`, `y3`, and derived `y_mid` keyed by `case_id` |
| `llm_judge.py` | GPT-5.4 judge: does the free text match the pathology category? |
| `tokens.py` | Repo-root Azure credentials (`derm_vlm_edit/tokens.py`, gitignored) |
| `annotator_accuracy.ipynb` | Strict and lenient accuracy of corrections vs MIDAS y16 |
| `annotator_accuracy_y3.ipynb` | Same tables on MIDAS y3 (malignant / benign / other) |
| `annotator_accuracy_ymid.ipynb` | Same tables on y_mid (5 morphological classes) |
| `extract.py` | Physician top-1 from `diagnosis_order` and the ranked slot |
| `utils.py` | Scores that top-1 against MIDAS and builds the accuracy tables |

## Inputs

Resolved from `edit_vlm/edit/shared/config.py`:

- `data/annotations_exports.csv` — annotation export. The physician's top-1 is the slot ranked first in `diagnosis_order`; a correction replaces that slot only when it is marked incorrect.
- `data/include_users.json` — the only annotators included in this folder. Models are DermatoLlama, GPT-5.3, and MedGemma.
- `data/data_share/midas_share.parquet`, `data/data_share/case_mapping.parquet` — MIDAS ground truth

## Run

```bash
cd derm_vlm_edit/data_norm/text_norm
jupyter notebook soft_normalize.ipynb
```
Set `USE_LLM = True` or `False` in cell 2. Run all cells.

With `USE_LLM = True`, every run calls GPT-5.4 on the current mismatches. A previous `llm_judgments.json` is not reused, so new annotations are judged when the notebook is rerun. The same free text and pathology label is asked only once inside that run.

## Output

Written to `data/normed/`:

- `edits_soft_normalized.csv` — one row per correction with `human_top1_y16_soft`
- `llm_judgments.json` — verdicts from this run (a record, not an input to the next run)

> **Note:** Stage 2 and stage 3 do not read this CSV yet. They rebuild edits
> from `annotations_exports.csv` using the rule-based `y16` label directly.
