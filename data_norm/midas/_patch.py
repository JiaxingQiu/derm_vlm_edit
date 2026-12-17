"""Known data-quality issues in ``release_midas.xlsx`` and opt-in fixes.

All issues live in the **upstream MIDAS data**, not in our processing code.
``data_utils.process_tabular()`` in ``derm_vlms`` faithfully converts the xlsx;
``_parquet._one()`` already handles disagreement gracefully (returns ``None``).

This module catalogues every verified problem and provides small, auditable
patches that can be applied to the in-memory parquet before analysis.

Usage::

    from midas._patch import KNOWN_ISSUES, apply_patches

    # Read-only: inspect what is wrong
    for issue in KNOWN_ISSUES:
        print(issue)

    # Opt-in: fix the in-memory DataFrame (does NOT overwrite the parquet)
    df = pd.read_parquet("data_share/midas_share.parquet")
    df, log = apply_patches(df)       # returns patched df + change log
    df, log = apply_patches(df, only=["y16"])  # apply only y16 fixes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


# ═══════════════════════════════════════════════════════════════════
# 1. Issue catalogue
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class _Issue:
    """One documented data-quality issue in the MIDAS parquet."""
    category: str           # "y16", "gender", "age"
    lesion_id: str
    description: str
    root_cause: str         # "two_biopsies" | "labeling_error" | "upstream"
    affected_files: tuple   # midas filenames of the bad rows
    correct_value: Optional[str] = None  # what the field should be (if known)
    field: Optional[str] = None          # column to patch
    notes: str = ""


# ── y16 disagreements (5 lesions) ────────────────────────────────
# Source: ``midas_path`` differs across images of the same lesion.
# _one() returns None when images disagree, so these lesions are
# already excluded from y16/y_mid scoring.  Patches let us recover
# them when the correct label can be determined from pathology.

_Y16_ISSUES = [
    # --- Two biopsies merged under one lesion_id ---
    _Issue(
        category="y16",
        lesion_id="13_r upper back_no",
        description=(
            "Two separate biopsies (BCC then SCC-in-situ) at the same body "
            "site, merged under one lesion_id.  Six rows total (3 + 3), "
            "with distinct pathology reports."
        ),
        root_cause="two_biopsies",
        affected_files=(
            "s-prd-663807641.jpg",   # 1ft  — SCC-in-situ (second biopsy)
            "s-prd-663807708.jpg",   # 6in
            "s-prd-663808391.jpg",   # dscope
        ),
        notes=(
            "First biopsy (uid 51-53): BCC, nodular type. "
            "Second biopsy (uid 79-81): SCC-in-situ.  These are truly "
            "different clinical encounters and should ideally be two "
            "separate lesion_ids.  No single correct y16."
        ),
    ),
    _Issue(
        category="y16",
        lesion_id="253_right cheek_no",
        description=(
            "Two separate biopsies (AK then SCC-in-situ) at the same body "
            "site, merged under one lesion_id.  Six rows (3 + 3), with "
            "distinct pathology reports.  Gender also flips (male → female "
            "on the second set)."
        ),
        root_cause="two_biopsies",
        affected_files=(
            "s-prd-636476275.jpg",   # 1ft  — SCC-in-situ (second biopsy)
            "s-prd-636476260.jpg",   # 6in
            "s-prd-636476298.jpg",   # dscope
        ),
        notes=(
            "First biopsy: actinic keratosis.  Second biopsy: SCC-in-situ.  "
            "May represent malignant transformation of the original AK."
        ),
    ),
    _Issue(
        category="y16",
        lesion_id="732_l lower eyelid_no",
        description=(
            "Two separate entries: 5 BCC images and 1 virtual image tagged "
            "as Dermatofibroma with its own pathology report.  Six rows."
        ),
        root_cause="two_biopsies",
        affected_files=(
            "s-prd-737409752.jpg",   # virtual — Dermatofibroma
        ),
        notes=(
            "The virtual image (uid 2126) has pathreport='dermatofibroma' "
            "while the other 5 images have BCC.  Likely a separate lesion "
            "incorrectly grouped under the same lesion_id."
        ),
    ),

    # --- Labeling errors on a single biopsy ---
    _Issue(
        category="y16",
        lesion_id="263_right shoulder_no",
        description=(
            "Dscope image mislabeled as 'Melanocytic Nevus'; should be "
            "'Other Benign'.  Same pathology report across all 3 images: "
            "'nevus lipomatosis superficialis'.  Gender also flips to "
            "'female' on the dscope row."
        ),
        root_cause="labeling_error",
        affected_files=("s-prd-532665240.jpg",),   # dscope
        field="y16",
        correct_value="Other Benign",
        notes=(
            "Nevus lipomatosis superficialis is a connective-tissue "
            "hamartoma, correctly classified as 'Other Benign', not a "
            "melanocytic nevus."
        ),
    ),
    _Issue(
        category="y16",
        lesion_id="351_left alar crease (peri-nasal)_no",
        description=(
            "Dscope image mislabeled as 'Other Benign'; should be 'Other "
            "Malignant'.  Same pathology report: 'basaloid neoplasm with "
            "sebaceous differentiation'.  Gender flips on two of three rows."
        ),
        root_cause="labeling_error",
        affected_files=("s-prd-591288298.jpg",),   # dscope
        field="y16",
        correct_value="Other Malignant",
        notes=(
            "Only 2 images for this lesion (1ft + dscope; 6in row has "
            "'malignant-other').  The pathology is unambiguously neoplastic, "
            "making 'Other Malignant' the correct label."
        ),
    ),
]


# ── Gender inconsistencies ───────────────────────────────────────
# 168 lesions (159 patients, 21.7%) in the xlsx have rows where
# midas_gender differs across images of the same lesion.
# This is too widespread to patch row-by-row; it is a systemic
# issue in the upstream MIDAS release.  Documented here for
# awareness — gender is not used in accuracy scoring.

_GENDER_ISSUE = _Issue(
    category="gender",
    lesion_id="(168 lesions, 159 patients)",
    description=(
        "21.7% of patients in release_midas.xlsx have different "
        "midas_gender values across images of the same lesion.  "
        "The flip is not limited to a specific imaging distance; "
        "it occurs across 6in, 1ft, and dscope images alike."
    ),
    root_cause="upstream",
    affected_files=(),
    notes=(
        "Does not affect accuracy scoring (gender is not used).  "
        "May affect any analysis that conditions on gender.  "
        "A majority-vote fix per patient_id is possible but not "
        "implemented here because the true gender is unknown."
    ),
)


# ── Age inconsistency ───────────────────────────────────────────

_AGE_ISSUE = _Issue(
    category="age",
    lesion_id="(patient 294)",
    description=(
        "Patient 294 has two different ages across images: 52 and 79.  "
        "Single patient affected."
    ),
    root_cause="upstream",
    affected_files=(),
    notes="Likely a data-entry error.  True age is unknown.",
)


KNOWN_ISSUES: tuple[_Issue, ...] = (*_Y16_ISSUES, _GENDER_ISSUE, _AGE_ISSUE)
"""All documented data-quality issues."""


# ═══════════════════════════════════════════════════════════════════
# 2. Opt-in patches
# ═══════════════════════════════════════════════════════════════════

def _build_file_index(df: pd.DataFrame) -> pd.Series:
    """Map each image_path's filename stem to its DataFrame index."""
    return df["image_path"].apply(
        lambda p: p.rsplit("/", 1)[-1] if isinstance(p, str) else ""
    )


def apply_patches(
    df: pd.DataFrame,
    only: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply known fixes to an in-memory copy of the parquet.

    Parameters
    ----------
    df : DataFrame
        Result of ``pd.read_parquet("midas_share.parquet")``.
    only : list of str, optional
        Restrict to these categories (e.g. ``["y16"]``).
        Default: apply all safe patches.

    Returns
    -------
    df : DataFrame
        Patched copy (original is not mutated).
    log : list of str
        Human-readable description of every change made.
    """
    df = df.copy()
    log: list[str] = []
    filenames = _build_file_index(df)
    categories = set(only) if only else {"y16"}  # only y16 patches are safe

    if "y16" in categories:
        for issue in _Y16_ISSUES:
            if issue.correct_value is None:
                # Two-biopsy cases: no single correct value — skip
                continue
            for fname in issue.affected_files:
                mask = filenames == fname
                n = mask.sum()
                if n == 0:
                    log.append(f"SKIP {fname}: not found in parquet")
                    continue
                old = df.loc[mask, "y16"].iloc[0]
                df.loc[mask, "y16"] = issue.correct_value
                msg = (
                    f"FIX {issue.lesion_id}: {fname} "
                    f"y16 '{old}' → '{issue.correct_value}'"
                )
                log.append(msg)

    return df, log


# ═══════════════════════════════════════════════════════════════════
# 3. Summary printer
# ═══════════════════════════════════════════════════════════════════

def print_summary() -> None:
    """Print a human-readable summary of all known issues."""
    by_cat: dict[str, list[_Issue]] = {}
    for issue in KNOWN_ISSUES:
        by_cat.setdefault(issue.category, []).append(issue)

    for cat, issues in by_cat.items():
        patchable = sum(1 for i in issues if i.correct_value is not None)
        print(f"\n{'=' * 60}")
        print(f"Category: {cat}  ({len(issues)} issues, {patchable} patchable)")
        print("=" * 60)
        for issue in issues:
            tag = "✓ patchable" if issue.correct_value else "⚠ document only"
            print(f"\n  [{tag}] {issue.lesion_id}")
            print(f"  Root cause: {issue.root_cause}")
            print(f"  {issue.description}")
            if issue.notes:
                print(f"  Notes: {issue.notes}")


if __name__ == "__main__":
    print_summary()
