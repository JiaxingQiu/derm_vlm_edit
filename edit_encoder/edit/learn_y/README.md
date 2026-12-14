# Learn Y — diagnosis ceiling

InfoNCE or SupCon between the image embedding and its diagnosis label.
`--label-col` is `train_y` (`y16`, `y_mid`, or `y3`). `--eval-col` is `eval_y`,
the retrieval partition, and can be any case column. Omit it to score the
training column. The checkpoint folder ends with the training column, for
example `learny-panderm-last_block-infonce-top3dx-y16`.

Interactive GPU: `edit_encoder/notebooks/run_learn_y.ipynb` (kernel `dermedit`).
Set `EDITOR` to `linear`, `last_block`, or `lora8`.

```bash
python -m edit_encoder.edit.learn_y.run --encoder panderm
```

Adapter and full dermoscopy embeddings land in
`edit_encoder/.cache/learn_y/learny-panderm-last_block-infonce-top3dx-y16/`. The viz lists that
name once the embedding file is there.
