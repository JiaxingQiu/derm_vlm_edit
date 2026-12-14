"""One pipeline for every editor: fit, apply, then kNN diagnosis consistency.

    from edit_encoder.edit.unlearn.editors import get_editor
    from edit_encoder.edit.shared.run import run

    report = run(get_editor("residualize"), encoder="panderm", seed=42)
"""

from __future__ import annotations


def run(editor, **kwargs) -> dict:
    """Fit ``editor`` and score the edited geometry.

    Keyword arguments are the notebook knobs (encoder, seed, device, and
    whatever that editor's ``fit`` and ``apply`` accept). Each editor
    ignores keys it does not use.
    """
    print(f"[edit] {editor.direction}/{editor.name}", flush=True)
    checkpoint = editor.fit(**kwargs)
    report = editor.apply(checkpoint=checkpoint, **kwargs)
    report["editor"] = editor.name
    report["direction"] = editor.direction
    report["checkpoint"] = str(checkpoint)
    return report
