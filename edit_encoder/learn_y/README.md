# Learn Y — diagnosis ceiling

InfoNCE between the image embedding and a learnable prototype of its y16
diagnosis. No reasoning. The base encoder stays frozen; a last-block LoRA
is the edit.

Interactive GPU: `notebooks/run.ipynb` (kernel `dermedit`).

```bash
python -m edit_encoder.learn_y.run --encoder panderm
```

Adapter and full dermoscopy embeddings land in
`edit_encoder/.cache/learn_y/learny-panderm-infonce/`. The viz lists that
name once the embedding file is there.
