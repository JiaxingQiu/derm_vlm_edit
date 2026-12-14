"""Unlearn editors. The notebook switches ``get_editor(name)``."""

from __future__ import annotations

_RESIDUAL = ("ols", "mlp", "inlp", "leace")
_VIEWS = ("byol", "dino", "jepa")


def available() -> list[str]:
    from edit_encoder.edit.unlearn.editors.image_editors import available as image_editors

    return (
        [f"residualize_{method}" for method in _RESIDUAL]
        + [f"views_{objective}" for objective in _VIEWS]
        + image_editors()
    )


def get_editor(name: str):
    key = name.lower().strip().replace("-", "_")
    if key == "residualize":
        key = "residualize_ols"
    if key == "views":
        key = "views_byol"
    if key.startswith("residualize_"):
        method = key.split("_", 1)[1]
        if method not in _RESIDUAL:
            raise ValueError(f"Unknown residual editor {name!r}. Expected one of {available()}")
        from edit_encoder.edit.unlearn.editors.residualize import ResidualizeEditor

        return ResidualizeEditor(method)
    if key.startswith("views_"):
        objective = key.split("_", 1)[1]
        from edit_encoder.edit.unlearn.editors.views import ViewsEditor

        return ViewsEditor(objective)
    if key.startswith("image_editors_"):
        from edit_encoder.edit.unlearn.editors.image_editors import get_image_editor

        return get_image_editor(key)
    if key.startswith("image_"):
        from edit_encoder.edit.unlearn.editors.image_editors import get_image_editor

        return get_image_editor("image_editors_" + key[len("image_"):])
    known = ", ".join(available())
    raise ValueError(f"Unknown unlearn editor {name!r}. Available: {known}")
