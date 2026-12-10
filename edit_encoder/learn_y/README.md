# Learn Y — diagnosis ceiling

InfoNCE or SupCon between the image embedding and its diagnosis label.
The default label is y16. Pass `--label-col y_mid` (or `label_col="y_mid"`
from the trainer) to supervise the 5-class morphological grouping instead.
y16 checkpoints keep their existing names. A y_mid run is saved with a
`-ymid` suffix so it does not overwrite them.

Interactive GPU: `edit_encoder/notebooks/run_learn_y.ipynb` (kernel `dermedit`).
Set `EDITOR` to `linear`, `last_block`, or `lora8`.

```bash
python -m edit_encoder.learn_y.run --encoder panderm
```

Adapter and full dermoscopy embeddings land in
`edit_encoder/.cache/learn_y/learny-panderm-infonce/`. The viz lists that
name once the embedding file is there.
