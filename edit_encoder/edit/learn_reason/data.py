"""What a learn_reason editor is allowed to read.

VLM reasoning text, and the image it describes. Diagnosis labels are not
part of this loader. No reasoning table is wired up yet.
"""

from __future__ import annotations


def load():
    raise NotImplementedError(
        "learn_reason has no reasoning table yet. "
        "Add that loader here, then add an editor under learn_reason/editors/."
    )
