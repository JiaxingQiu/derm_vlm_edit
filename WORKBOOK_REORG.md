# Repo Reorganization Workbook

**Goal**: Consolidate scattered data preprocessing into one universal
`data_norm/data_engineering/` package. Merge redundant modules. Every
downstream consumer imports from this single package.

---

## 1  Current state — every file and what it does

### A. `edit_vlm/edit/shared/data_engineering/` (already grouped)

| File | LOC | Role | Imports |
|---|---|---|---|
| `normalize_dx.py` | 406 | y16/y_mid/y3 taxonomy maps + free-text→y16 rules | standalone |
| `midas.py` | 220 | Load parquet, strip bad y3, derive labels, `by_case()` | `config`, `normalize_dx` |
| `inclusion.py` | 260 | Lesion inclusion criteria, STROBE counts, label breakdown | `config`, `normalize_dx` |
| `extract_dx.py` | 242 | Parse VLM response → top-1/top-3 diagnosis names | standalone |
| `parse_annotations.py` | 192 | `AnnotationRecord` dataclass, wraps `extract.py` | `extract` (text_norm) |

### B. `edit_vlm/edit/shared/` (mixed universal + editing)

| File | LOC | Role | Universal? |
|---|---|---|---|
| `config.py` | 157 | Paths + experiment switches + model hints | **Mixed** — paths are universal, experiment knobs are editing-only |
| `derm_dataset.py` | 84 | Edit-set → ReasonEdit `ex` schema + generate loop | Editing |
| `retrieval_diagnostics.py` | 68 | Retrieval accuracy & copy rate | Editing |
| `retrieval_images.py` | 103 | Retrieval-image mode switching | Editing |
| `retrieval_crop.py` | 83 | YOLO / MaLViL lesion crop for retrieval key | Editing |

### C. `data_norm/text_norm/` (annotation parsing + scoring)

| File | LOC | Role | Universal? |
|---|---|---|---|
| `reviews.py` | 218 | Universal annotation parser: `Review`, `Slot`, `rank()` | **Yes** |
| `extract.py` | 63 | Backward-compat wrappers around `reviews.py` | **Yes** (thin wrapper) |
| `gt.py` | 44 | Ground truth keyed by case_id — calls `midas.by_case()` | **Yes** (thin wrapper) |
| `utils.py` | 288 | Accuracy scoring tables (strict / lenient, by model/annotator) | **Yes** |
| `llm_judge.py` | 85 | GPT-5.4 soft-match judge (Azure) | **Yes** |
| `soft_normalize.ipynb` | 1433 | Produces `llm_judgments.json` | **Yes** (notebook) |
| `README.md` | 132 | Documentation | — |

### D. `data_norm/data_summary/`

| File | LOC | Role |
|---|---|---|
| `strobe.py` | 333 | STROBE flow diagram renderer | 
| `data_summary.ipynb` | 621 | Reference notebook (runs STROBE + counts) |

---

## 2  Merge analysis

### 2a. Obvious merges (thin wrappers → parent)

| Wrapper | LOC | Parent | Reason |
|---|---|---|---|
| `gt.py` | 44 | `midas.py` | Three one-liner dict comprehensions calling `by_case()`. No independent logic. |
| `extract.py` | 63 | `reviews.py` | Delegates everything to `reviews.py`. Adds `load_annotations()` + user/model constants. |

**After merge**: 2 fewer files, 0 lost functionality.

### 2b. Strong merge candidate

| Candidate | Into | Reason |
|---|---|---|
| `parse_annotations.py` | `reviews.py` | Both parse `annotations_exports.csv`. `parse_annotations` wraps `extract.py` which wraps `reviews.py` — a 3-layer chain. Also has a **duplicate** `filter_records` function (lines 147–191). The `AnnotationRecord` dataclass can live alongside `Review`. |

**Risk**: `parse_annotations.py` is used by the editing pipeline (`build_edit_set.py`).
**Mitigation**: Keep `AnnotationRecord` + `load_records()` in the merged file. Editing code just updates its import.

### 2c. Split candidate

| File | Action | Reason |
|---|---|---|
| `config.py` (157 LOC) | Split into **`paths.py`** (universal) + **editing `config.py`** (stays) | Lines 1–28 are universal paths. Lines 30–157 are experiment switches, model hints, ReasonEdit knobs. Everything in `data_engineering/` only needs the paths. |

### 2d. Rename candidates (clarity)

| Current | Proposed | Why |
|---|---|---|
| `normalize_dx.py` | `taxonomy.py` | It defines the MIDAS taxonomy (y16, y_mid, y3 maps) AND normalizes free text. "Taxonomy" captures both roles. |
| `extract_dx.py` | `parse_vlm.py` | "Extract dx" is vague. This parses VLM free-text responses. |

### 2e. Keep as-is (no merge benefit)

| File | Reason |
|---|---|
| `inclusion.py` | Distinct, well-scoped (cohort filters + STROBE counts) |
| `strobe.py` | Visualization, distinct from data logic |
| `utils.py` | Scoring logic is substantial (288 LOC), separate concern from parsing |
| `llm_judge.py` | External API dependency (Azure GPT-5.4), natural boundary |

---

## 3  Proposed target layout

```
data_norm/
  data_engineering/                     ← universal shared preprocessing
    __init__.py                         ← re-exports for convenience
    paths.py                            ← universal paths & data root constants
                                           (carved out of config.py lines 1–28)
    taxonomy.py                         ← MIDAS y16/y_mid/y3 maps + free-text normalization
                                           (renamed from normalize_dx.py)
    midas.py                            ← parquet loading + ground truth
                                           (absorbed gt.py: load_gt, load_y3, load_y_mid)
    inclusion.py                        ← lesion inclusion criteria, STROBE counts
                                           (unchanged)
    parse_vlm.py                        ← VLM response → diagnosis names
                                           (renamed from extract_dx.py)
    annotations.py                      ← universal annotation parser
                                           (reviews.py + extract.py + parse_annotations.py merged)
                                           exports: Review, Slot, rank(), load_reviews(),
                                           AnnotationRecord, load_records(), load_annotations(),
                                           physician_top1()
    strobe.py                           ← STROBE flow diagram renderer
                                           (moved from data_summary/)
    data_summary.ipynb                  ← reference notebook
                                           (moved from data_summary/)
    README.md                           ← unified documentation

  text_norm/                            ← scoring & evaluation layer
    utils.py                            ← accuracy tables (strict / lenient)
    llm_judge.py                        ← GPT-5.4 soft-match judge
    soft_normalize.ipynb                ← produces llm_judgments.json
    README.md                           ← updated documentation

  data_summary/                         ← DELETED (contents moved to data_engineering/)

edit_vlm/edit/
  shared/
    config.py                           ← editing-specific only
                                           (experiment switches, model hints, result dirs)
                                           imports paths from data_engineering.paths
    derm_dataset.py                     ← edit-set records → ReasonEdit schema
    retrieval_diagnostics.py            ← retrieval accuracy
    retrieval_images.py                 ← retrieval image switching
    retrieval_crop.py                   ← lesion crop
    data_engineering/                   ← DELETED (moved to data_norm/)
```

### File count before vs after

| | Before | After |
|---|---|---|
| `data_engineering/` modules | 5 | **8** (universal preprocessing + STROBE) |
| `text_norm/` modules | 5 + 2 notebooks | **2 + 1 notebook** (scoring & eval only) |
| `data_summary/` modules | 1 + 1 notebook | **0** (absorbed into data_engineering/) |
| `edit_vlm/edit/shared/` | 5 + config | **5 + config** (editing only) |
| Total `.py` files | 16 | **11** (5 merged away) |

---

## 4  Dependency graph (target)

```
paths.py                  ← standalone (paths, constants)
    │
taxonomy.py               ← standalone (y16/y_mid/y3 rules)
    │
    ├── midas.py           ← paths + taxonomy
    │      └── load_gt(), load_y3(), load_y_mid()   [absorbed gt.py]
    │
    ├── inclusion.py       ← paths + taxonomy
    │
    └── parse_vlm.py       ← standalone (regex parsing)

annotations.py            ← paths
    └── Review, Slot, rank(), AnnotationRecord,
        load_reviews(), load_records(), load_annotations()

scoring.py                ← taxonomy + midas + annotations
llm_judge.py              ← standalone (Azure API)
strobe.py                 ← inclusion
```

No circular dependencies. Clean DAG.

---

## 5  Migration steps

### Phase 1: Create `data_norm/data_engineering/` and move universal files

1. **Create** `data_norm/data_engineering/__init__.py`
2. **Create** `data_norm/data_engineering/paths.py`
   - Extract lines 1–28 from `config.py` (DATA_ROOT, DATA_SHARE, etc.)
   - Add `ANNOTATIONS_CSV`, `FROZEN_RESULTS`, `IMAGE_ROOT`
3. **Copy + rename** `normalize_dx.py` → `taxonomy.py`
4. **Copy** `midas.py`, update imports to use `paths` instead of `config`
5. **Copy** `inclusion.py`, update imports
6. **Copy + rename** `extract_dx.py` → `parse_vlm.py`

### Phase 2: Merge thin wrappers

7. **Absorb `gt.py`** into `midas.py`
   - Add `load_gt()`, `load_y3()`, `load_y_mid()` functions
   - These are 3 one-liner dict comprehensions
8. **Merge `reviews.py` + `extract.py`** → `annotations.py`
   - `reviews.py` (218 LOC) becomes the core
   - `extract.py` functions (`slot_text`, `physician_top1`, `load_annotations`) added at bottom
   - User/model constants (`ANNOTATORS`, `SHORT_NAME`, `MODELS`) from extract.py included
9. **Merge `parse_annotations.py`** → `annotations.py`
   - `AnnotationRecord`, `load_records()`, `filter_records()` added
   - Remove duplicate `filter_records` (lines 170–191)

### Phase 3: Move remaining files

10. **Move** `strobe.py` → `data_engineering/strobe.py`
11. **Move** `data_summary.ipynb` → `data_engineering/data_summary.ipynb`
12. **Keep** `text_norm/utils.py`, `text_norm/llm_judge.py`, `text_norm/soft_normalize.ipynb` in place
    - Update their imports to point to `data_engineering.*`
13. **Write** unified `data_engineering/README.md` + update `text_norm/README.md`

### Phase 4: Update all imports

15. **`edit_vlm/edit/shared/config.py`**: strip universal paths, import from `data_engineering.paths`
16. **`edit_vlm/edit/shared/derm_dataset.py`**: `from data_engineering.parse_vlm import extract_top1`
17. **`edit_vlm/edit/shared/retrieval_diagnostics.py`**: `from data_engineering.taxonomy import normalize`
18. **`edit_vlm/edit/shared/retrieval_images.py`**: import paths from `data_engineering.paths`
19. **`edit_vlm/edit/human/viz/`**: update imports to `data_engineering.midas`, `.annotations`, etc.
20. **Delete** old locations: `data_summary/`, `edit_vlm/edit/shared/data_engineering/`
21. **Clean** `text_norm/` — remove `reviews.py`, `extract.py`, `gt.py` (now in `data_engineering/`)

### Phase 5: Verify

21. Run `data_summary.ipynb` — STROBE counts must match
22. Run viz app on port 7861 — GT stars, all panels work
23. Run scoring notebook — accuracy tables unchanged
24. Run `soft_normalize.ipynb` — llm_judgments.json unchanged

---

## 6  Decisions (locked during the move)

| # | Decision |
|---|---|
| 1 | `normalize_dx.py` → `taxonomy.py` |
| 2 | `extract_dx.py` → `parse_vlm.py` |
| 3 | Universal paths live in `paths.py`. `edit/shared/config.py` re-exports them. |
| 4 | `reviews.py` + `extract.py` + `parse_annotations.py` → `annotations.py` |
| 5 | `text_norm/` stays: `utils.py`, `llm_judge.py`, `soft_normalize.ipynb` |
| 6 | `build_edit_set.py` moved up to `edit/shared/` (editing-specific). Its imports were updated because the file moved with the package. |
| 7 | Downstream imports outside that file were left unchanged on purpose. |

---

## 7  Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Import path breakage across many files | High | Phase 4 is systematic; `rg` for every old import path |
| `sys.path` hacks accumulate | Medium | New layout uses proper relative imports within the package; `sys.path` hacks only at entry points (notebooks, CLI scripts) |
| `config.py` split may break editing code | Medium | Editing `config.py` imports from `paths.py`; no loss of symbols |
| `parse_annotations.py` has duplicate function | Low | Merge deletes the duplicate |
| Notebooks hardcode `sys.path` inserts | Low | Update the 2–3 path lines in each notebook |
