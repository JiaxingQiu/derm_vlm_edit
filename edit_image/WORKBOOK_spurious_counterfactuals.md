# Workbook: Spurious Counterfactual Image Generation

## Goal

A **shared** set of counterfactual image transforms for dermoscopy images that
can add or remove spurious (non-diagnostic) artifacts. These serve three uses:

1. **Viz interface** — interactive "edit & re-embed" to see how each artifact
   moves an image in embedding space
2. **Evaluation** — replace the mild-augmentation image generality test with a
   spurious-invariance test
3. **Unlearn training** — the view-agreement LoRA adapter already uses a subset
   of these; share them from one place

---

## Canonical spurious artifacts

Aligned with `edit_encoder/unlearn/label_spurious/` (the detection/labeling
side) and the `spurious_labels_gpt54.csv` columns.

| # | Artifact                    | Label column                | Detection method                                              | Counterfactual generation                                                                                                   | Difficulty   |
| - | --------------------------- | --------------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 1 | **Black background**  | `black_background`        | Pixel: fraction of near-black pixels outside inscribed circle | Paste circular field onto black square, or remove black padding                                                             | Easy         |
| 2 | **Temperature**       | `temperature`             | Pixel: (mean R − mean B) / (mean R + mean B) on skin ring    | Shift R/B channels by ±δ — `views._temperature()` already exists                                                       | Done ✅      |
| 3 | **Body position**     | `body_position_gpt54`     | VLM: visible anatomical landmarks?                            | ⛔ Not counterfactual-generatable — anatomical structures cannot be synthetically added/removed without changing pathology | Skip         |
| 4 | **Dermoscope border** | `dermoscope_border_gpt54` | VLM: sharp physical rim visible?                              | Draw a dark ring/arc at the edge of the circular field, with hard boundary and slight metallic sheen                        | Medium       |
| 5 | **Hair (dense)**      | `hair_dense_gpt54`        | VLM: 3-class (NONE / PERIPHERAL / OVERLAY)                    | Bézier dark strands — `views._hair()` exists for sparse (12) and dense (70)                                             | Done ✅      |
| 6 | **Purple ink**        | `purple_ink_gpt54`        | VLM: surgical pen marks?                                      | Cross-hatched scribbles — `views._markers()` exists                                                                      | Done ✅      |
| 7 | **Ruler**             | `ruler_gpt54`             | VLM: separate physical ruler visible?                         | Synthetic white ruler strip with printed ticks/numbers, placed at the edge of the dermoscopy field                          | Medium–Hard |

---

## Layout

One class, constructed by editor name. One file per editor. Artifacts are names.

```
edit_image/
  __init__.py          # Editor("manual")
  manual.py            # hand-drawn generators for every artifact
  WORKBOOK_spurious_counterfactuals.md
```

A later editor is a sibling file with the same `apply`:

```
edit_image/
  __init__.py
  manual.py
  dermaflux.py
  didgen.py
  lesiongen.py
```

```python
from eng.image_norm import Editor

editor = Editor("manual", seed=0)
edited = editor.apply(image, "hair", density="overlay")
edited = Editor("dermaflux").apply(image, "hair", density="overlay")
```

Ablation is the name: same image, same artifact, swap `"manual"` for
`"dermaflux"`, `"didgen"`, or `"lesiongen"`.

`apply(image, artifact, **params) -> Image` is the whole interface.
Each editor file exports that function. `Editor` only looks the name up
and calls it. An editor that cannot do an artifact raises.

The current work is `manual` only.

DermaFlux, DiDGen, and LesionGen are text-to-image lesion generators.
To sit behind this interface, each wrapper still has to start from the
given dermoscopy image and change only the named artifact. A model that
can only sample a new lesion does not answer whether retrieval moved
because of that artifact.

Body position is not in the artifact list.

Composing several artifacts (the unlearn view sampler) stays in
`edit_encoder/unlearn/views.py`. It calls `Editor.apply` once per artifact.
The editor itself does one artifact at a time.

---

## Per-artifact design notes

### 1. Black background

**What it is**: Square black padding around the circular dermoscopy field.
Many dermoscope images have this; some are tightly cropped and don't.

**Generation**: Find the circular field boundary (luminance threshold), create
a square canvas with black outside the circle. For images that already have a
tight crop, inscribe them in a circle on a black square.

**Detection reference**: `label_spurious/black_background.py` —
`score_image()` uses an inscribed circle at 0.46× radius.

### 2. Temperature (warm/cool shift)

**What it is**: Color cast from the dermoscope light source or white balance.
Warm = more red, cool = more blue.

**Generation**: Already implemented in `views._temperature(delta)`.
`delta > 0` warms (multiply R by 1+δ, B by 1−δ). Range: ±0.5.

**Detection reference**: `label_spurious/temperature.py` —
`score_image()` computes (mean R − mean B)/(mean R + mean B) on a skin ring.

### 3. Body position — SKIP

Anatomical landmarks (nail plate, ear cartilage, scalp follicles, sole ridge)
are biological structure, not imaging artifacts. Cannot be synthetically added
without altering the clinical content. Excluded from counterfactual generation.

### 4. Dermoscope border (dark rim)

**What it is**: The metallic/plastic housing of the dermoscope visible as a
sharp dark ring at the edge of the illuminated field. Different from soft
vignetting (gradual darkening) or black padding.

**Generation approach**:

- Detect the circular field boundary
- Draw a dark annular ring (2–8 px wide) just inside the boundary
- Use a slight radial gradient and noise to simulate metallic/plastic finish
- Opacity 0.6–0.9 to vary severity

**Detection reference**: `label_spurious/dermoscope_border.py` — VLM prompt
distinguishes sharp physical rim from soft vignetting.

### 5. Hair (dense)

**What it is**: Dark hair strands overlaying or surrounding the lesion. Three
levels: NONE (no significant hair), PERIPHERAL (visible but not covering
lesion), OVERLAY (dense, obstructing the view).

**Generation**: Already implemented in `views._hair(variant)`:

- `variant < 2` → sparse (~12 strands) → maps to PERIPHERAL
- `variant >= 2` → dense (~70 strands) → maps to OVERLAY
- Uses Bézier curves with one main direction, slight bend, natural color

**Parameterization for viz**:

- Slider: 0 (none) → 1 (peripheral, ~12 strands) → 2 (overlay, ~70 strands)
- 🔀 reseed button to get a different random arrangement

**Detection reference**: `label_spurious/hair_dense.py` — VLM 3-class label;
`label_spurious/hair.py` — pixel-based DullRazor (deprecated for color dropdown).

### 6. Purple ink

**What it is**: Surgical pen marks — dots, crosses, or scribbles in purple/violet
ink drawn on the skin by a clinician before or after biopsy.

**Generation**: Already implemented in `views._markers(variant)`:

- 6 scribble clusters arranged on a ring around the center
- Purple/violet ink colors (R 80–120, G 25–50, B 130–175)
- Cross-hatched strokes, 10 arms per cluster

**Detection reference**: `label_spurious/purple_ink.py` — VLM yes/no.

### 7. Ruler

**What it is**: A separate white/colored plastic ruler or measuring tape placed
next to the lesion by the clinician. Visible as a strip with printed numbers
and tick marks overlapping the edge of the dermoscopy field.

**Generation approach** (most complex):

- Create a synthetic ruler strip: white/off-white rectangle with:
  - Black tick marks at regular intervals (mm scale)
  - Printed numerals (0, 1, 2, …) at cm intervals
  - Slight transparency variation (semi-translucent plastic look)
- Place it along one edge of the circular field, partially overlapping
- Randomize: position (top/bottom/left/right), angle (slight tilt),
  scale (tick spacing), and opacity
- Use PIL `ImageDraw` for ticks + `ImageFont` (or draw digits as short lines)
  to avoid font dependency

**Key detail from real images** (see screenshot): the ruler is a **white strip
with dark markings** that sits at the periphery of the dermoscopy circle,
partly inside and partly outside the field of view. It has a distinctive
straight edge that cuts across the circular field.

**Detection reference**: `label_spurious/ruler.py` — VLM yes/no; prompt
explicitly distinguishes from dermoscope's built-in scale ticks.

---

## Integration plan

### Phase 1: `edit_image` + viz integration

1. **Create `edit_image/manual.py` and `edit_image/__init__.py`**

   - Move `_temperature`, `_hair`, `_markers`, and their helpers from
     `edit_encoder/unlearn/views.py` into `manual.py`
   - Add black background, dermoscope border, and ruler in the same file
   - `Editor("manual").apply(image, artifact, **params)`
2. **Refactor `views.py`** so `make_views` calls `Editor.apply`
3. **Add `/api/apply_spurious` endpoint** to `viz/interface/app.py`

   - Input: `{index, artifacts: {hair: 2, purple_ink: 1, ...}, seed}`
   - Output: modified JPEG
   - Client displays it, existing Re-embed button handles encoding
4. **Add artifact controls to `index.html`** editor panel

   - Per-artifact toggles/sliders below existing temperature/brightness/blur
   - "Apply artifacts" button fetches server-rendered image
   - 🔀 reseed button per artifact
   - Optional: "Sweep all" batch mode

### Phase 2: Evaluation — spurious image generality

A composed counterfactual image is one draw from a product of independent
random variables. Each artifact is gated by an independent Bernoulli and,
when active, parameterised by its own distribution:

$$
\tilde{x} = f_K \circ \cdots \circ f_1(x), \qquad f_k \sim
\begin{cases}
\text{artifact}_k(\theta_k) & \text{w.p. } p_k \\
\text{id} & \text{w.p. } 1 - p_k
\end{cases}
$$

| $k$ | Artifact         | Gate $p_k$ (default) | Parameter $\theta_k$                        |
| --- | ---------------- | -------------------- | -------------------------------------------- |
| 1   | black_background | 0.5                  | —                                            |
| 2   | temperature      | 0.5                  | $\delta \sim \text{Uniform}(-0.5,\;0.5)$    |
| 3   | dscope_border    | 0.5                  | —                                            |
| 4   | hair             | 0.5                  | density $\sim \text{Cat}(\text{periph},\;\text{overlay})$ |
| 5   | purple_ink       | 0.5                  | —                                            |
| 6   | ruler            | 0.5                  | —                                            |
| 7   | augment (mild)   | 1                    | rotation, jitter (always on)                 |

Composition order is fixed. Gates are mutually independent. One seed per
(user, model, uid) determines the full draw, so the process is
deterministic and reproducible.

**Image generality** = $\mathbb{E}\!\bigl[\mathbf{1}[\,\text{answer}(\tilde{x}) = \text{answer}(x)\,]\bigr]$, estimated by one deterministic draw per test case.

Per-artifact breakdown comes for free: the seed determines which gates
fired, so results can be sliced post-hoc (e.g. "accuracy when hair was
on", "accuracy when ruler + border co-occurred") without separate runs.

5. **`Editor.compose(image, seed, config)`** — one draw from the joint
   distribution above. Defaults are `ComposeConfig` (gates 0.5, augment on).
6. **`eval_image`** calls `compose` on the retrieval key. `strong=True`
   (scaler ablation) is photometric `augment` only, still via `edit_image`.
7. **The draw is logged** on each case as `draw`: which gates fired and
   which parameters were sampled.

### Phase 3: Unlearn training views

6. **Richer composed views** for `views_{byol,dino,jepa}`
   - Add ruler and dscope border to the view composition
   - Already uses hair + markers + temperature + crop

---

## Status

| Artifact         | Labeled        | Generated | In views.py | In viz      | In eval |
| ---------------- | -------------- | --------- | ----------- | ----------- | ------- |
| Black background | ✅ pixel       | ✅ manual | ☐ next     | ✅          | ✅ composed |
| Temperature      | ✅ pixel       | ✅ manual | ✅          | ✅ (slider) | ✅ composed |
| Body position    | ✅ VLM         | ⛔ skip   | ⛔          | ⛔          | ⛔          |
| Dscope border    | ✅ VLM         | ✅ manual | ☐ next     | ✅          | ✅ composed |
| Hair (dense)     | ✅ VLM 3-class | ✅ manual | ✅          | ✅          | ✅ composed |
| Purple ink       | ✅ VLM         | ✅ manual | ✅          | ✅          | ✅ composed |
| Ruler            | ✅ VLM         | ✅ manual | ☐ next     | ✅          | ✅ composed |

---

## Open questions

- [ ] Ruler: should we use a bitmap ruler texture (screenshot a real ruler) or
  fully synthetic drawing?  Fully synthetic is more reproducible but may
  look less realistic.
- [ ] Dscope border: should we support partial arcs (quarter ring) in addition
  to full rings?  Real borders vary in coverage.
- [ ] Black background: add or remove?  Adding is easy; removing (inpainting
  the black region) is harder and may not matter for the invariance test.
- [ ] Severity levels: binary (on/off) or graded for every artifact?
  Hair already has 3 levels. Others could have light/heavy variants.
