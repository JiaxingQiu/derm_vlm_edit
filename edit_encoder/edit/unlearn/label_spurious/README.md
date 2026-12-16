# Label spurious attributes

The seven artifacts from the slide. `notebooks/run.ipynb` labels them in order.

| # | File | Slide group | Method | Few-shot |
|---|------|-------------|--------|----------|
| 1 | `temperature.py` | Image | pixel score | — |
| 2 | `black_background.py` | Image | pixel score | — |
| 3 | `hair.py` | Subject | pixel score (DullRazor) | — |
| 4 | `dermoscope_border.py` | Domain | GPT-5.4 | `FEW_SHOT` |
| 5 | `ruler.py` | Domain | GPT-5.4 | `FEW_SHOT` |
| 6 | `purple_ink.py` | Domain | GPT-5.4 | `FEW_SHOT` |
| 7 | `body_position.py` | Subject | GPT-5.4 | `FEW_SHOT` |

## Few-shot examples

VLM artifacts stay **0-shot** unless the artifact name is in `FEW_SHOT` in the
first notebook cell. Example images live in `examples/`:

```
examples/
  {artifact}_yes1.jpg   # event example 1
  {artifact}_yes2.jpg   # event example 2
  {artifact}_no1.jpg    # clean example 1
  {artifact}_no2.jpg    # clean example 2
```

`REDO` in that same cell is the only wipe. It deletes those checkpoints, then
every section resumes from whatever file is still in `tmp/`. Rerun an
interrupted section to continue. Set `REDO = set()` before rerunning the first
cell, or a partial redo is deleted again.

## Setup

Azure keys live in the repo-root `tokens.py` (gitignored). This folder reads that file.

## Output

Pixel checkpoints are `tmp/temperature.csv`, `tmp/black_background.csv`, and
`tmp/hair.csv`. Each VLM run is its own file, named with the model:
`tmp/ruler_gpt54.csv`, then `tmp/ruler_opus48.csv` if you switch `MODEL`.
The column inside uses the same name. Raw replies are
`tmp/hair_gpt54_raw.csv`. The merge cell writes one final table per model,
`ai_labels/spurious_labels_gpt54.csv` and `ai_labels/spurious_labels_opus48.csv`,
each containing the pixel scores plus that model's labels.
