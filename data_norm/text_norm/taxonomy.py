"""Normalize free-text dermatology diagnosis names.

Human corrections and VLM predictions are messy free text
(e.g. "BCC", "dysplastic nevus", "Lichenoid keratosis", "Blue nevus vs melanoma").
This module canonicalizes them and maps to the 16-class MIDAS `y16` taxonomy.

Public API
----------
normalize(raw)         -> NormDx   full normalization (norm string + y16/y_mid/y3)
to_y16(raw)            -> str|None shortcut: free text -> y16 label
to_y_mid(raw)          -> str|None shortcut: free text -> 5-class morphological label
to_y3(raw)             -> str|None shortcut: free text -> malignant / benign / other
match_y16(pred, y16)   -> bool     universal y16 comparison
match_y_mid(pred, mid) -> bool     universal y_mid comparison
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional


# 16-class MIDAS taxonomy (see data_share/midas_share_dictionary.json -> y16)
CANON_Y16 = [
    "Basal Cell Carcinoma",
    "Melanocytic Nevus",
    "Other Benign",
    "Seborrheic Keratosis",
    "Melanoma",
    "Squamous Cell Carcinoma",
    "Actinic Keratosis",
    "Squamous Cell Carcinoma In Situ",
    "Melanocytic Lesion",
    "Dermatofibroma",
    "Non-neoplastic",
    "Hemangioma",
    "Fibrous Papule",
    "Other Malignant",
    "Melanocytic Tumor",
    "Unknown",
]

# MIDAS y3 grouping — single source of truth, matches the MIDAS paper
# (Chiou et al. Fig 1). midas.py derives y3 from y16 through this dict on
# every load; the parquet's own y3 column (based on midas_path prefixes) is
# never used.
#
# Benign / malignant follow Figure 1 exactly. Non-neoplastic and Unknown are
# "other" so that every y16-labeled image keeps a y3 label (no additional
# dropout beyond the y16 NaN filter).
CANON_Y3 = ("malignant", "benign", "other")
Y16_TO_Y3 = {
    "Basal Cell Carcinoma": "malignant",
    "Squamous Cell Carcinoma": "malignant",
    "Squamous Cell Carcinoma In Situ": "malignant",
    "Melanoma": "malignant",
    "Other Malignant": "malignant",
    "Actinic Keratosis": "benign",
    "Melanocytic Nevus": "benign",
    "Seborrheic Keratosis": "benign",
    "Dermatofibroma": "benign",
    "Hemangioma": "benign",
    "Fibrous Papule": "benign",
    "Other Benign": "benign",
    "Melanocytic Lesion": "benign",
    "Melanocytic Tumor": "benign",
    "Non-neoplastic": "other",
    "Unknown": "other",
}
assert set(Y16_TO_Y3) == set(CANON_Y16)
assert set(Y16_TO_Y3.values()) == set(CANON_Y3)

# 6-class clinically meaningful grouping of y16. See README.md in this directory.
# Melanoma is separated from benign melanocytic lesions because it is the
# highest-stakes malignancy and should not be masked by a benign-majority bucket.
CANON_Y_MID = (
    "Melanoma",
    "Melanocytic benign",
    "BCC",
    "Squamous neoplasia",
    "Benign keratosis",
    "Other",
)
Y16_TO_Y_MID = {
    "Basal Cell Carcinoma": "BCC",
    "Squamous Cell Carcinoma": "Squamous neoplasia",
    "Squamous Cell Carcinoma In Situ": "Squamous neoplasia",
    "Actinic Keratosis": "Squamous neoplasia",
    "Melanoma": "Melanoma",
    "Melanocytic Nevus": "Melanocytic benign",
    "Melanocytic Lesion": "Melanocytic benign",
    "Melanocytic Tumor": "Melanocytic benign",
    "Seborrheic Keratosis": "Benign keratosis",
    "Other Benign": "Other",
    "Dermatofibroma": "Other",
    "Hemangioma": "Other",
    "Fibrous Papule": "Other",
    "Non-neoplastic": "Other",
    "Other Malignant": "Other",
    "Unknown": "Other",
}
assert set(Y16_TO_Y_MID) == set(CANON_Y16)
assert set(Y16_TO_Y_MID.values()) == set(CANON_Y_MID)

# Case-insensitive exact lookup — guarantees canonical y16 names always round-trip.
_Y16_EXACT = {label.lower(): label for label in CANON_Y16}

# Common dermatology abbreviations and known typos -> full canonical phrase.
# Applied token-wise after lowercasing.  Multi-word keys are handled in _expand.
_ABBREV = {
    "sccis": "squamous cell carcinoma in situ",
    "scc is": "squamous cell carcinoma in situ",
    "scc in situ": "squamous cell carcinoma in situ",
    "bcc": "basal cell carcinoma",
    "scc": "squamous cell carcinoma",
    "ssc": "squamous cell carcinoma",          # common typo for SCC
    "ak": "actinic keratosis",
    "hak": "hypertrophic actinic keratosis",
    "sk": "seborrheic keratosis",
    "eic": "epidermal inclusion cyst",
    "blk": "benign lichenoid keratosis",
    "lplk": "lichenoid keratosis",
    "deratofibroma": "dermatofibroma",          # typo
    "caricnoma": "carcinoma",                   # typo
    "neevus": "nevus",                          # typo
    "verrucus": "verruca",                      # typo
    "aimp": "atypical intraepidermal melanocytic proliferation",
    "afk": "atypical fibroxanthoma",
    "afxs": "atypical fibroxanthoma",
    "ppd": "pigmented purpuric dermatosis",
    "grovers": "grover disease",
    "grover's": "grover disease",
}

# Normalized (lowercased, abbrev-expanded) substring -> y16 canonical label.
# First match wins, so more specific rules come before general ones.
# Intentionally hand-curated for reproducibility and paper documentation.
_Y16_RULES = [
    # ── Carcinomas ───────────────────────────────────────────────────────
    ("basal cell carcinoma",               "Basal Cell Carcinoma"),
    ("squamous cell carcinoma in situ",    "Squamous Cell Carcinoma In Situ"),
    ("bowen disease",                      "Squamous Cell Carcinoma In Situ"),
    ("bowen's disease",                    "Squamous Cell Carcinoma In Situ"),
    ("squamous cell carcinoma",            "Squamous Cell Carcinoma"),
    ("keratoacanthoma",                    "Squamous Cell Carcinoma"),
    ("sebaceous carcinoma",                "Other Malignant"),
    ("angiosarcoma",                       "Other Malignant"),
    ("merkel cell",                        "Other Malignant"),
    ("kaposi sarcoma",                     "Other Malignant"),
    ("lymphoma",                           "Other Malignant"),
    ("atypical fibroxanthoma",             "Other Malignant"),

    # ── Melanocytic malignant ────────────────────────────────────────────
    ("melanocytic proliferation",          "Melanocytic Lesion"),
    ("melanocytic lesion",                 "Melanocytic Lesion"),
    ("melanoma",                           "Melanoma"),

    # ── Actinic / pre-malignant keratoses ────────────────────────────────
    ("actinic keratosis",                  "Actinic Keratosis"),
    ("actinic keratoses",                  "Actinic Keratosis"),
    ("actinic cheilitis",                  "Actinic Keratosis"),

    # ── Seborrheic keratosis family ──────────────────────────────────────
    # LPLK rules must precede "lichen planus" to avoid Non-neoplastic match
    ("lichen planus-like keratosis",       "Seborrheic Keratosis"),
    ("lichenoid keratosis",                "Seborrheic Keratosis"),
    ("seborrheic keratosis",               "Seborrheic Keratosis"),
    ("seborrheic keratoses",               "Seborrheic Keratosis"),

    # ── Melanocytic benign ───────────────────────────────────────────────
    ("dysplastic nevus",                   "Melanocytic Nevus"),
    ("atypical nevus",                     "Melanocytic Nevus"),
    ("blue nevus",                         "Melanocytic Nevus"),
    ("spitz nevus",                        "Melanocytic Nevus"),
    ("nevus",                              "Melanocytic Nevus"),
    ("dysplastic",                         "Melanocytic Nevus"),
    ("lentigines",                         "Melanocytic Lesion"),
    ("lentigo",                            "Melanocytic Lesion"),

    # ── Structural benign ────────────────────────────────────────────────
    ("dermatofibroma",                     "Dermatofibroma"),
    ("fibrous papule",                     "Fibrous Papule"),
    ("fibroepithelial polyp",              "Fibrous Papule"),
    ("skin tag",                           "Other Benign"),
    ("acrochordon",                        "Other Benign"),

    # ── Vascular ─────────────────────────────────────────────────────────
    ("pyogenic granuloma",                 "Other Benign"),
    ("cherry angioma",                     "Hemangioma"),
    ("spider angioma",                     "Hemangioma"),
    ("angioma",                            "Hemangioma"),
    ("hemangioma",                         "Hemangioma"),

    # ── Other benign neoplasms ───────────────────────────────────────────
    ("juvenile xanthogranuloma",           "Other Benign"),
    ("xanthogranuloma",                    "Other Benign"),
    ("sebaceous adenoma",                  "Other Benign"),
    ("sebaceoma",                          "Other Benign"),
    ("trichilemmoma",                      "Other Benign"),
    ("syringoma",                          "Other Benign"),
    ("xanthoma",                           "Other Benign"),
    ("neurofibroma",                       "Other Benign"),
    ("epidermal inclusion cyst",           "Other Benign"),
    ("epidermoid cyst",                    "Other Benign"),
    ("sebaceous hyperplasia",              "Other Benign"),
    ("lipoma",                             "Other Benign"),
    ("milia",                              "Other Benign"),
    ("cyst",                               "Other Benign"),

    # ── Non-neoplastic: infections ───────────────────────────────────────
    ("verruca",                            "Non-neoplastic"),
    ("wart",                               "Non-neoplastic"),
    ("molluscum",                          "Non-neoplastic"),
    ("herpes",                             "Non-neoplastic"),
    ("tinea",                              "Non-neoplastic"),
    ("impetigo",                           "Non-neoplastic"),
    ("ecthyma",                            "Non-neoplastic"),
    ("demodicosis",                        "Non-neoplastic"),
    ("fungal infection",                   "Non-neoplastic"),
    ("abscess",                            "Non-neoplastic"),
    ("folliculitis",                       "Non-neoplastic"),
    ("furuncle",                           "Non-neoplastic"),
    ("pseudofolliculitis",                 "Non-neoplastic"),
    ("sycosis",                            "Non-neoplastic"),

    # ── Non-neoplastic: inflammatory / immune ────────────────────────────
    ("acne",                               "Non-neoplastic"),
    ("rosacea",                            "Non-neoplastic"),
    ("psoriasis",                          "Non-neoplastic"),
    ("lichen planus",                      "Non-neoplastic"),
    ("eczema",                             "Non-neoplastic"),
    ("dermatitis",                         "Non-neoplastic"),
    ("prurigo",                            "Non-neoplastic"),
    ("lichen simplex",                     "Non-neoplastic"),
    ("vitiligo",                           "Non-neoplastic"),
    ("granuloma annulare",                 "Non-neoplastic"),
    ("grover disease",                     "Non-neoplastic"),
    ("grover's disease",                   "Non-neoplastic"),
    ("pigmented purpuric dermatosis",      "Non-neoplastic"),
    ("purpuric dermatosis",                "Non-neoplastic"),
    ("porokeratosis",                      "Non-neoplastic"),

    # ── Non-neoplastic: other ────────────────────────────────────────────
    ("arthropod bite",                     "Non-neoplastic"),
    ("insect bite",                        "Non-neoplastic"),
    ("bite reaction",                      "Non-neoplastic"),
    ("alopecia",                           "Non-neoplastic"),
    ("scar",                               "Non-neoplastic"),
    ("comedone",                           "Non-neoplastic"),
    ("dilated pore",                       "Non-neoplastic"),
    ("actinic skin damage",                "Non-neoplastic"),
    ("actinic damage",                     "Non-neoplastic"),
    ("sun damage",                         "Non-neoplastic"),
    ("favre",                              "Non-neoplastic"),
    ("hair follicle",                      "Non-neoplastic"),
    ("inflammatory nodule",                "Non-neoplastic"),
    ("inflammatory lesion",                "Non-neoplastic"),
    ("inflammatory papule",                "Non-neoplastic"),
    ("bruise",                             "Non-neoplastic"),
    ("clavus",                             "Non-neoplastic"),
    ("excoriation",                        "Non-neoplastic"),
    ("telangiectasia",                     "Non-neoplastic"),
    ("telangiectasias",                    "Non-neoplastic"),
    ("hypopigmentation",                   "Non-neoplastic"),
    ("hyperpigmentation",                  "Non-neoplastic"),
    ("hypomelanosis",                      "Non-neoplastic"),
    ("leukoplakia",                        "Non-neoplastic"),
    ("morphea",                            "Non-neoplastic"),

    # ── Ambiguous / mixed ────────────────────────────────────────────────
    ("collision",                          "Unknown"),
]

# Tokens that indicate the annotator listed several diagnoses (a differential),
# rather than a single top-1 answer.
# Note: "or" is intentionally excluded — in derm free text it typically joins
# adjectives describing *one* lesion (e.g. "inflamed or irritated SK"),
# not separate diagnoses.  Actual differentials use "vs", "/", or ",".
_MULTI_RE = re.compile(r"\bvs\.?\b|/|,", re.IGNORECASE)


@dataclass
class NormDx:
    raw: str
    norm: str            # canonical single top-1 string (lowercased)
    y16: Optional[str]   # best-effort 16-class label, or None
    is_multi: bool       # True if the raw text listed multiple diagnoses
    y_mid: Optional[str] = None  # 5-class collapse of y16, or None
    y3: Optional[str] = None     # malignant / benign / other


def _clean(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("\u2013", "-").replace("\u2014", "-")  # en-dash / em-dash → hyphen
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .;:-")
    return s


def _expand_abbrev(s: str) -> str:
    """Expand whole-string and whole-token abbreviations."""
    if s in _ABBREV:
        return _ABBREV[s]
    # multi-word abbrevs
    for k, v in _ABBREV.items():
        if " " in k and k in s:
            s = s.replace(k, v)
    # single-token abbrevs
    toks = [_ABBREV.get(t, t) for t in s.split(" ")]
    return " ".join(toks)


def _first_component(s: str) -> str:
    """For a multi-diagnosis string, return the first listed diagnosis."""
    parts = re.split(r"\bvs\.?\b|/|,", s, flags=re.IGNORECASE)
    parts = [p.strip() for p in parts if p.strip()]
    return parts[0] if parts else s


def _to_y16(norm: str) -> Optional[str]:
    # Exact canonical match first — round-tripping is structurally guaranteed.
    if norm in _Y16_EXACT:
        return _Y16_EXACT[norm]
    # Substring synonym rules for clinical terms (e.g. "BCC", "dysplastic nevus").
    for substr, label in _Y16_RULES:
        if substr in norm:
            return label
    return None


def normalize(raw: str) -> NormDx:
    """Normalize a free-text diagnosis into a canonical top-1 + coarse y16 label."""
    cleaned = _clean(raw)
    multi = bool(_MULTI_RE.search(cleaned))
    top1 = _first_component(cleaned) if multi else cleaned
    norm = _expand_abbrev(_clean(top1))
    y16 = _to_y16(norm)
    if y16 is None and multi:
        # The split may have broken an adjective pair ("inflamed/irritated SK").
        # Try the whole string before giving up.
        full_norm = _expand_abbrev(cleaned)
        full_y16 = _to_y16(full_norm)
        if full_y16 is not None:
            y16 = full_y16
            norm = full_norm
    return NormDx(
        raw=raw,
        norm=norm,
        y16=y16,
        is_multi=multi,
        y_mid=Y16_TO_Y_MID.get(y16) if y16 else None,
        y3=Y16_TO_Y3.get(y16) if y16 else None,
    )


def to_y16(raw: str) -> Optional[str]:
    """Map free text to a y16 label.  Shortcut for ``normalize(raw).y16``."""
    return normalize(raw).y16


def to_y3(raw: str) -> Optional[str]:
    """Map free text to y3 by collapsing its y16 label. None if y16 is unknown."""
    label = to_y16(raw)
    return Y16_TO_Y3.get(label) if label else None


def to_y_mid(raw: str) -> Optional[str]:
    """Map free text to y_mid by collapsing its y16 label. None if y16 is unknown."""
    label = to_y16(raw)
    return Y16_TO_Y_MID.get(label) if label else None


def match_y16(pred_text: str, target_y16: str) -> bool:
    """Universal y16 comparison: does *pred_text* map to *target_y16*?"""
    if not pred_text:
        return False
    return normalize(pred_text).y16 == target_y16


def match_y_mid(pred_text: str, target_y_mid: str) -> bool:
    """Universal y_mid comparison: does *pred_text* map to *target_y_mid*?"""
    if not pred_text:
        return False
    return to_y_mid(pred_text) == target_y_mid


def to_dict(nd: NormDx) -> dict:
    return asdict(nd)


if __name__ == "__main__":  # quick manual check
    samples = [
        "BCC", "dysplastic nevus", "Lichenoid keratosis", "AK", "SCCis",
        "Blue nevus vs melanoma vs recurrent nevus", "Acne", "scar",
        "AK/HAK, SCC in situ, SCC, Benign Lichenoid Keratosis",
        # edge cases from annotation export
        "Inflamed or irritated seborrheic keratosis",
        "Traumatized or inflamed melanocytic nevus",
        "Bowen disease", "SSC", "deratofibroma",
        "Pyogenic granuloma", "Cherry angioma", "folliculitis",
        "Verruca vulgaris", "skin tag", "Lichen planus\u2013like keratosis",
        "Molluscum contagiosum", "Tinea cruris", "Psoriasis",
    ]
    for s in samples:
        nd = normalize(s)
        print(f"{s!r:55s} -> norm={nd.norm!r:45s} y16={nd.y16!r:35s} y_mid={nd.y_mid!r:22s} y3={nd.y3!r:12s} multi={nd.is_multi}")
