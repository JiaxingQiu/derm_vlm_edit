"""Graph / network-science diagnostics for spurious bias in embedding space.

Future implementation.  Planned metrics:

* **Diagnosis modularity Q** — Newman modularity of the embedding kNN graph
  with communities defined by diagnosis labels.  Measures how well the
  embedding space clusters by pathology.

* **Artifact modularity Q** — same graph, communities defined by each
  spurious attribute (hair, ruler, temperature, …).  High Q signals that
  the encoder organises images by that artifact.

* **Assortativity** — Newman assortativity coefficient per attribute.
  Scalar summary of label–label correlation across edges.

* **Q ratio** — artifact Q / diagnosis Q.  Values > 1 indicate the spurious
  attribute dominates the local geometry more than the diagnostic label.

Relies on:
    - ``edit_encoder.eval.retrieval`` for the shared distance matrix
    - ``reasonedit.auto_scaler.modularity_core.ModularityCore`` for Q computation
    - Spurious attribute labels from ``edit_encoder.edit.unlearn.label_spurious``
    - Optionally, counterfactual images from ``edit_image`` for
      interventional (not just observational) bias measurement

See also:
    "Grounding Inductive Biases in Natural Images", NeurIPS 2021
    "On Background Bias in Deep Metric Learning", 2022
"""

from __future__ import annotations
