# Label spurious attributes

The seven artifacts from the slide. `notebooks/run.ipynb` scores them in that order. A cut is chosen from that artifact's histogram and image grid, then saved on its own.

| File | Slide group | What it measures |
|------|-------------|------------------|
| `temperature.py` | Image | Warm–cool score on the surrounding skin |
| `black_background.py` | Image | Near-black fraction outside the circular field |
| `dermoscope_border.py` | Domain | Dark ring at the edge of the field |
| `ruler.py` | Domain | Periodic ticks along the inner border |
| `purple_ink.py` | Domain | Purple ink via GPT-5.4 + Opus 4.8 |
| `hair.py` | Subject | Thin dark-structure coverage |
| `body_position.py` | Subject | Anatomical site copied from MIDAS |

`tokens.py` in this folder supplies the Azure keys. It is read only by the purple-ink section.

Output lands in `results/{artifact}.csv`. The last notebook cell joins them into `results/spurious_labels.csv`.
