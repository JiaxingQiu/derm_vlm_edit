# Label spurious attributes

The seven artifacts from the slide. `notebooks/run.ipynb` labels them in order.

| # | File | Slide group | Method | Few-shot |
|---|------|-------------|--------|----------|
| 1 | `temperature.py` | Image | pixel score | — |
| 2 | `black_background.py` | Image | pixel score | — |
| 3 | `dermoscope_border.py` | Domain | GPT-5.4 | 0→4-shot |
| 4 | `ruler.py` | Domain | GPT-5.4 | 0→4-shot |
| 5 | `purple_ink.py` | Domain | GPT-5.4 | 0→4-shot |
| 6 | `hair.py` | Subject | GPT-5.4 | 0-shot |
| 7 | `body_position.py` | Subject | GPT-5.4 | 0-shot |

## Few-shot examples

All VLM artifacts run **0-shot** by default. To upgrade to **4-shot**, drop
2 event + 2 clean example images into `examples/`:

```
examples/
  {artifact}_yes1.jpg   # event example 1
  {artifact}_yes2.jpg   # event example 2
  {artifact}_no1.jpg    # clean example 1
  {artifact}_no2.jpg    # clean example 2
```

The labeler auto-detects these and switches to 4-shot. Force 0-shot with
`few_shot=False` in the notebook call.

## Setup

Place `tokens.py` with Azure keys in this folder (read only by VLM sections).

## Output

Pixel checkpoints are `tmp/temperature.csv` and `tmp/black_background.csv`.
Each VLM run is its own file, named with the model:
`tmp/hair_gpt54.csv`, then `tmp/hair_opus48.csv` if you switch `MODEL`.
The column inside uses the same name. Raw replies are
`tmp/hair_gpt54_raw.csv`. The merge cell writes one final table per model,
`ai_labels/spurious_labels_gpt54.csv` and `ai_labels/spurious_labels_opus48.csv`,
each containing the pixel scores plus that model's labels.
