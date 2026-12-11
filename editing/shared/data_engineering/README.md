# Data Engineering — Label Taxonomy

This directory holds the canonical label definitions for all downstream tasks
(data normalisation, editing, edit-encoder training and evaluation).

The single source of truth for the taxonomy is **`normalize_dx.py`**.
`Y16_TO_Y_MID` is the mapping below. `to_y_mid()` and `match_y_mid()` collapse
free text the same way y3 does: the y16 rules run first, then this dictionary.

The single source of truth for the MIDAS image table is **`midas.py`**.
`load_midas(mode)` is what the encoder and the viz plot. It drops a lesion
whose y16 labels disagree. `by_case()` keeps every case for annotation
scoring, and can still return a `y_mid` when those y16 labels share one group.

It defines three granularity levels of the diagnosis taxonomy:

| Level | Classes | Purpose |
|-------|---------|---------|
| **y3** | 3 | Malignancy triage: `malignant`, `benign`, `other` |
| **y_mid** | 5 | Morphological / dermoscopic grouping (this document) |
| **y16** | 16 | Fine-grained MIDAS diagnosis |

---

## y_mid — Intermediate Grouping (5 classes)

y16 is too granular for the encoder to learn reliably from dermoscopic images
alone (several classes have < 15 samples). y3 is too coarse to capture
clinically meaningful dermoscopic structure. **y_mid** sits between them,
grouping y16 categories by **shared dermoscopic morphology and clinical
lineage**, informed by existing benchmark taxonomies and the dermatology
literature.

### Final mapping

| y_mid | y16 members | N | % |
|-------|-------------|--:|--:|
| **Melanocytic** | Melanocytic Nevus (189), Melanoma (77), Melanocytic Lesion (36), Melanocytic Tumor (2) | 304 | 31.9 |
| **BCC** | Basal Cell Carcinoma (198) | 198 | 20.8 |
| **Squamous neoplasia** | Actinic Keratosis (62), Squamous Cell Carcinoma In Situ (53), Squamous Cell Carcinoma (68) | 183 | 19.2 |
| **Other** | Other Benign (137), Dermatofibroma (16), Non-neoplastic (13), Hemangioma (10), Fibrous Papule (6), Other Malignant (4), Unknown (2) | 188 | 19.7 |
| **Benign keratosis** | Seborrheic Keratosis (79) | 79 | 8.3 |
| | **Total** | **952** | **100** |

### Complete y16 → y_mid lookup

```
Basal Cell Carcinoma          → BCC
Actinic Keratosis             → Squamous neoplasia
Squamous Cell Carcinoma In Situ → Squamous neoplasia
Squamous Cell Carcinoma       → Squamous neoplasia
Melanocytic Nevus             → Melanocytic
Melanoma                      → Melanocytic
Melanocytic Lesion            → Melanocytic
Melanocytic Tumor             → Melanocytic
Seborrheic Keratosis          → Benign keratosis
Other Benign                  → Other
Dermatofibroma                → Other
Hemangioma                    → Other
Fibrous Papule                → Other
Non-neoplastic                → Other
Other Malignant               → Other
Unknown                       → Other
```

### Hierarchy

```
y3 = malignant
 ├─ y_mid = BCC
 │    └─ Basal Cell Carcinoma (198)
 ├─ y_mid = Squamous neoplasia
 │    ├─ Actinic Keratosis (62)
 │    ├─ Squamous Cell Carcinoma In Situ (53)
 │    └─ Squamous Cell Carcinoma (68)
 └─ y_mid = Other  (4 samples)
      └─ Other Malignant (4)

y3 = benign
 ├─ y_mid = Melanocytic  (189 samples)
 │    └─ Melanocytic Nevus (189)
 ├─ y_mid = Benign keratosis
 │    └─ Seborrheic Keratosis (79)
 └─ y_mid = Other  (169 samples)
      ├─ Other Benign (137)
      ├─ Dermatofibroma (16)
      ├─ Hemangioma (10)
      └─ Fibrous Papule (6)

y3 = other
 ├─ y_mid = Melanocytic  (38 samples)
 │    ├─ Melanocytic Lesion (36)
 │    └─ Melanocytic Tumor (2)
 └─ y_mid = Other  (15 samples)
      ├─ Non-neoplastic (13)
      └─ Unknown (2)
```

> **Note:** y_mid does *not* nest cleanly inside y3. "Melanocytic" spans
> y3=benign (nevi) and y3=other (ambiguous melanocytic lesions), and "Other"
> spans all three y3 classes. This is intentional — y_mid captures
> **dermoscopic / morphological similarity**, while y3 captures
> **malignancy status**. They are complementary, not hierarchical.

---

## Literature justification for each merge

### Squamous neoplasia (AK + SCCIS + SCC)

Actinic keratosis, squamous cell carcinoma in situ (Bowen disease), and
invasive squamous cell carcinoma form a well-established **dermoscopic
progression model**. Zalaudek et al. (JAAD, 2012) describe a continuous
spectrum from AK through SCCIS to invasive SCC, sharing overlapping
dermoscopic features (scaling, rosettes, white structureless areas,
vascular patterns that evolve with invasion depth).

> Zalaudek I, Giacomel J, Argenziano G, et al. Dermoscopy of facial
> nonpigmented actinic keratosis. *British Journal of Dermatology*.
> 2006;155(5):951-956.
>
> Zalaudek I, Giacomel J, Schmid K, et al. Dermatoscopy of facial actinic
> keratosis, intraepidermal carcinoma, and invasive squamous cell carcinoma:
> a progression model. *J Am Acad Dermatol*. 2012;66(4):589-597.

**Alternatives considered:**
- *AKIEC (AK + SCCIS only, N=115)*: Used by HAM10000 (Tschandl et al.,
  Nature 2018). Excludes invasive SCC.
- *SCC (SCC + SCCIS, N=121)*: Used in MIDAS-based studies.
- *Keratinocyte carcinoma (BCC + SCC + SCCIS, N=319)*: Broader tissue-origin
  grouping, but BCC and SCC have distinct dermoscopic criteria (arborizing
  vessels vs. white structureless areas), making a single class less
  dermoscopically coherent.

**Decision:** We chose the full squamous spectrum (AK + SCCIS + SCC) because
the progression model is well-supported and the shared dermoscopic features
make this group learnable. BCC is kept separate because its dermoscopy is
highly distinctive (arborizing vessels, blue-gray ovoid nests, leaf-like
structures).

### BCC (standalone)

Basal cell carcinoma has a highly distinctive dermoscopic signature unlike
any other skin lesion class: arborizing (tree-like) vessels, blue-gray ovoid
nests, leaf-like areas, spoke-wheel structures, and ulceration. It is the
single largest y16 class (N=198) and is kept as a standalone group in
HAM10000, ISIC challenges, and most dermoscopic classification benchmarks.

> Menzies SW, Westerhoff K, Rabinovitz H, et al. Surface microscopy of
> pigmented basal cell carcinoma. *Arch Dermatol*. 2000;136(8):1012-1016.
>
> Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large
> collection of multi-source dermatoscopic images of common pigmented skin
> lesions. *Sci Data*. 2018;5:180161.

### Melanocytic (Melanocytic Nevus + Melanoma + Melanocytic Lesion + Melanocytic Tumor)

Melanocytic lesions share fundamental dermoscopic structures rooted in their
common cell of origin: pigment network (typical or atypical), globules/dots,
streaks, and blue-white structures. ISIC-DX and DERM12345 use melanocytic
origin as a higher-level grouping. This grouping captures the shared
dermoscopic morphology without implying identical malignancy status — the y3
label separately handles the benign/malignant distinction.

> Codella N, Rotemberg V, Tschandl P, et al. Skin lesion analysis toward
> melanoma detection 2018: a challenge hosted by the International Skin
> Imaging Collaboration (ISIC). arXiv:1902.03368. 2019.
>
> Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset. *Sci Data*.
> 2018;5:180161.
>
> Daneshjou R, Vodrahalli K, Novoa RA, et al. Disparities in dermatology
> AI performance on a diverse, curated clinical image set. *Sci Adv*.
> 2022;8(32):eabq6147.

### Benign keratosis (Seborrheic Keratosis)

Seborrheic keratosis has distinctive dermoscopic features (milia-like cysts,
comedo-like openings, fissures/ridges, sharp demarcation, "fat fingers"
pattern). HAM10000 groups SK with other benign keratosis-like lesions.
In our dataset SK is the only y16 category with these features, so it maps
1:1 at the intermediate level.

> Braun RP, Rabinovitz HS, Oliviero M, et al. Dermoscopy of pigmented
> seborrheic keratosis: a morphological study. *Arch Dermatol*.
> 2002;138(12):1556-1560.
>
> Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset. *Sci Data*.
> 2018;5:180161.

### Other (catch-all)

This group pools the remaining y16 categories that do not share a cohesive
dermoscopic signature with any of the four main groups above:

- **Other Benign** (137): heterogeneous benign neoplasms (cysts, skin tags,
  neurofibromas, sebaceous hyperplasia, etc.)
- **Dermatofibroma** (16): benign fibrous lesion; distinctive central white
  patch but too few samples for a standalone intermediate class
- **Hemangioma** (10): vascular lesion; HAM10000 and BCN20000 use a broader
  vascular class, but N=10 is too small to stand alone
- **Fibrous Papule** (6): benign, too rare for a standalone class
- **Non-neoplastic** (13): inflammatory/infectious conditions (warts,
  dermatitis, etc.); dermoscopically heterogeneous
- **Other Malignant** (4): rare malignancies (sebaceous carcinoma,
  angiosarcoma, Merkel cell); y3=malignant still correctly labels these
- **Unknown** (2): ambiguous/collision cases

ISIC-DX supports a benign superclass for practical pooling of non-melanocytic
benign entities. We extend this to include the remaining rare and
heterogeneous categories, since all have N < 20 individually (except Other
Benign, which is itself a catch-all in the y16 taxonomy).

> Rotemberg V, Kurtansky N, Betz-Stablein B, et al. A patient-centric
> dataset of images and metadata for identifying melanomas using clinical
> context. *Sci Data*. 2021;8:34.

---

## Design rationale

1. **Dermoscopic learnability over pathological purity.** y_mid groups by
   shared visual features in dermoscopic images, not by histological
   diagnosis. This is why melanocytic nevi (benign) group with melanoma
   (malignant) — they look related under the dermatoscope.

2. **No group too small.** Every y_mid class has ≥ 79 samples, enough for
   contrastive learning and kNN evaluation. The smallest y16 classes (Fibrous
   Papule=6, Other Malignant=4, Melanocytic Tumor=2, Unknown=2) are absorbed
   into larger groups.

3. **Complementary to y3, not redundant.** y_mid and y3 encode different
   axes (morphology vs. malignancy). Together they provide richer supervision
   than either alone.

4. **Benchmark-aligned.** The grouping draws on HAM10000, ISIC-DX, DERM12345,
   and BCN20000 taxonomies, making results more comparable to published work.
