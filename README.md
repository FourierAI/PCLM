# PCLM

PCLM localizes a requested class with frozen CLIP features, foreground–background
support prototypes, and overlapping local views. This package provides support
construction, image inference, and pixel average precision evaluation from local
files. It accompanies the revised manuscript.

## Setup

Run the commands below from this directory, using Python 3.12. Install the
dependencies into an environment with the appropriate CPU or CUDA PyTorch build:

```bash
python -m pip install .
# For RGB inference, also install a suitable PyTorch build (pip install ".[inference]").
python -m unittest discover -s tests -v
python -m pclm --help
```

The requirements record the existing research environment. Fresh dependency
installation is a separate step; the numerical checks use only NumPy, SciPy,
Pillow, and scikit-learn.

The OpenAI CLIP model construction code is included in `pclm/_vendor/`, with
its original MIT license. Obtain the official **ViT-B/16** checkpoint through
[OpenAI CLIP](https://github.com/openai/CLIP) and give its local path with
`--checkpoint`. The command verifies the pinned SHA-256 in
`configs/pclm_vit_b16.json` before loading it. Commands do not fetch model weights.

## 1. Build the class prototypes

Create `supports.json`; image and mask paths are relative to that file:

```json
{
  "class_name": "chair",
  "supports": [
    {"image": "support1.jpg", "mask": "support1_mask.png"},
    {"image": "support2.jpg", "mask": "support2_mask.png"}
  ]
}
```

Each image and mask must have matching original dimensions. Masks use
**0 = background, 1 = foreground, 255 = ignored**. For a semantic class-index
mask with VOC conventions (0 = background and 255 = ignore), add
`"class_id": 9` (for example) to its support record. ADE20K and Pets masks
require the conversion below first; omit `class_id` after conversion. The configured
paper setting uses five supports; the command accepts any positive count.
Every support must retain foreground and background after nearest resizing.

```bash
python -m pclm build-supports \
  --supports supports.json \
  --checkpoint /path/to/ViT-B-16.pt --device cuda:0 \
  --output outputs/chair_centers.npz
```

## 2. Infer a query heatmap

```bash
python -m pclm predict \
  --image /path/to/query.jpg --centers outputs/chair_centers.npz \
  --checkpoint /path/to/ViT-B-16.pt --device cuda:0 \
  --output outputs/chair_heatmap.npz
```

Use `--device cpu` for CPU execution. The NPZ `score` array is a signed
224 × 224 map aligned to the resized whole image. Positive values indicate
greater similarity to the foreground prototype. Set `--views global` to run
the corresponding single-view ablation; the default is `overlap9`.

## 3. Evaluate localization metrics

```bash
python -m pclm evaluate \
  --score outputs/chair_heatmap.npz --mask /path/to/query_mask.png \
  --output outputs/chair_metrics.json
```

Evaluation uses nearest mask resizing, excludes ignored pixels, and uses
threshold-grouped average precision, independently checked against scikit-learn, so equal-score pixels are
handled together. `--class-id` is only for single-target semantic masks with
VOC conventions (0 = background and 255 = ignore). It does not infer a dataset,
remap ADE20K void labels, or merge multiple target IDs. To evaluate a set,
use `--manifest queries.json` with this structure:

```json
{
  "queries": [
    {"id": "query1-chair", "score": "outputs/q1.npz", "mask": "masks/q1.png"},
    {"id": "query2-chair", "score": "outputs/q2.npz", "mask": "masks/q2.png"}
  ]
}
```

Paths are relative to the manifest. Each record may include `class_id`.
The report contains per-query AP, exact uniform-tie pointing (`P_U`), zero-threshold
foreground IoU (`IoU0`, score >= 0), and first-maximum pointing (`P_first`). It
also reports arithmetic mean AP in fraction and percentage units. The two
foreground fractions have distinct denominators: `foreground_fraction_known`
excludes ignored pixels, while `foreground_fraction_canvas` divides by all
224 × 224 canvas pixels. The paper's small-target category-union criterion uses
`foreground_fraction_canvas < 0.05`.

This command evaluates a single support bank. See [benchmark tools and coverage](benchmarks/README.md)
for the separate bank aggregation, statistical analysis, and experiment metadata,
[benchmarks/TABLE_COVERAGE.csv](benchmarks/TABLE_COVERAGE.csv) for per-table
computational stage support, and `TABLE_DATA_INDEX.csv` in the
[public Google Drive data folder](https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1)
for table-to-file provenance.
These routines do not automatically reconstruct missing benchmark inputs, ship
all external benchmark runners in the wheel, or replay every historical
confidence interval through the primary preset.

## Dataset-specific mask conversion

The inference and evaluation commands consume **0 = background, 1 = target,
255 = ignored**. Convert original annotations before using them; the converter
preserves the original image size, and the other commands subsequently use
nearest resizing to 224 × 224.

```bash
# VOC single-class mask: retain original 255 as ignore and 0 as background.
python -m pclm convert-mask --dataset voc --class-ids 9 \
  --input voc_class_indices.png --output chair_mask.png
# ADE20K original indexed PNG: 0 is void, person is ID 13.
python -m pclm convert-mask --dataset ade20k --class-ids 13 \
  --input ade_class_indices.png --output person_mask.png
# The paper's ADE20K tvmonitor category is the union of these original IDs.
python -m pclm convert-mask --dataset ade20k --class-ids 90 142 144 \
  --input ade_class_indices.png --output tvmonitor_mask.png
# Oxford-IIIT Pets original trimap: 1=pet, 2=background, 3=ignored boundary.
python -m pclm convert-mask --dataset pets \
  --input pets_trimap.png --output pet_mask.png
```

Do **not** pass `--class-id` again when evaluating these canonical masks.
ADE20K target IDs use the original 1–150 annotation convention; a preprocessed
0–149 training-label array must first be restored to the original IDs. The
converter cannot identify a category mapping from a class name. Pets cat/dog
query and support selection uses the annotation metadata; the trimap alone
only identifies the foreground animal. COCO evaluation requires annotation-level unions of all stored target-category
segmentations with positive area, **including crowd annotations**; other pixels
are background and there are no ignore pixels. The separate native-area strata
use only non-crowd instance areas and do not change those evaluation masks.
This PNG label converter does not construct COCO annotation unions. The paper's CUB provider masks are binarized at intensity >=128 (foreground 1,
otherwise background 0). For a 0/255 binary provider mask, this maps foreground
255 to 1; passing it unchanged would incorrectly mark foreground as ignored. Dataset selection and official annotation resources
are described in [benchmark tools and coverage](benchmarks/README.md).


## Numerical protocol

- OpenAI CLIP ViT-B/16 is frozen and executed in FP32 through transformer block 9.
  Patch tokens are passed through CLIP's final layer normalization and projection,
  then normalized. RGB support/query paths make the paper's FP16-storage → FP32-scoring
  roundtrip. Feature-level `fit` and `localize` accept already prepared FP32
  tokens; they do not repeat this roundtrip.
- Supports are warped to 224 × 224. Soft foreground/background weights are the
  foreground/background pixel counts divided by all pixels in each patch
  (256 for ViT-B/16). Ignored pixels contribute to neither numerator, so the two
  weights can sum to less than one. The two region means are normalized
  per support, averaged equally across supports, and normalized again.
  To preserve archived FP32 results, the implementation retains its historical
  second center-normalization pass. It rejects a class mean with norm below
  `1e-12` (or a nonfinite norm) before this step, rather than assigning a unit
  direction to a near-cancelled mean. Choose another valid support set when
  this explicit `ValueError` is raised.
- Queries first become a shared 224 × 224 canvas. Nine 112 × 112 windows at stride
  56 are independently resized and encoded. Their contrast scores receive
  no smoothing. PIL bilinear interpolation projects each raw score grid to its
  112 × 112 footprint. Fusion uses fixed positive Gaussian weights evaluated at
  patch centers, sigma 0.5, nearest-expanded to the same footprint. The weighted
  sum is divided by the sum of weights at each canvas pixel.
- Scoring retains the historical two-dot-product order, `z @ fg - z @ bg`.
  This package stores both FP32 centers (4 KiB per class). Their algebraic
  difference is a single 512-dimensional FP32 direction (2 KiB); computing with
  that direction changes floating-point operation order and can change ties.
  This wrapper uses the archived order for numerical comparability.

The unit checks cover soft masks and ignored pixels, equal source weighting,
projection boundaries and coverage, constant-score preservation, and AP ties.
`PROVENANCE.md` records the original project modules and release checks.

## Package scope

This is a standalone PCLM implementation extracted from the research code.
The Python package does not bundle dataset assets or archived experiment outputs.
Generated experimental outputs from this study—including per-query and per-bank
metrics, bootstrap statistical outputs, experiment configurations,
`Protocol_Manifests.zip`, figure-derived outputs, and separately packaged
archived prediction grids—are publicly available in a Google Drive folder
(2026-12-08 data release; v0.3.3 computational baseline commit
`f658a9ed933d06d338cc424817afedf1af7aeb07`) at
<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>. Original
third-party benchmark images and annotations, OpenAI CLIP model weights, and
unavailable intermediate feature caches remain external dependencies not
redistributed here; archived prediction grids are generated study outputs rather
than feature tensors or original images/masks. The release checks validate the
numerical extraction and input contracts; they do not constitute a new run of
the paper benchmark. [benchmarks/README.md](benchmarks/README.md) maps the
available utilities to the paper's experiment groups and states the remaining
inputs and runners needed for full reproduction.
The original PCLM code does not include an additional license grant (public
access to data files does not grant an additional code license). The
included third-party CLIP code retains its MIT license in `pclm/_vendor/CLIP_LICENSE`.

## Python API and cache replay

Feature-level inference needs no checkpoint or original workspace. It casts
inputs, including explicitly supplied foreground/background centers, to FP32
before scoring without renormalizing descriptors or applying an FP16 roundtrip.
External centers may be real numeric arrays or nested lists; each region must
have shape `[1, dimension]` and remain finite after FP32 conversion. Invalid
centers raise `ValueError`. Conversion does not modify the caller's inputs.
For the archived experimental arithmetic, pass descriptors already converted
from FP32 to FP16 and back to FP32, without renormalizing after reload; the RGB
entry points perform this conversion automatically:

```python
from pclm import PCLM, replay, pixel_metrics

model = PCLM().fit(support_patches, support_masks)
score = model.localize(query_patches)
# support_patches: [K, 196, 512], masks: K binary/ignore masks
# query_patches: [9, 196, 512], projected unit-token features, FP32
# Select query_patches = cached_patches[1:] for a ten-view cache.
metrics = pixel_metrics(score, query_mask)
```

RGB inputs use the same frozen encoder and bicubic canvas/crop preparation:

```python
model = PCLM.from_checkpoint("/path/to/ViT-B-16.pt", device="cpu")
model.fit_images(support_images, support_masks)
score = model.localize_image(query_image)
```

Replay stored raw margins directly, with no model weights:

```bash
python -m pclm replay --input raw_scores.npz --key raw_scores --output map.npz
# For a [5, 10, 14, 14] archive containing a global view followed by nine windows:
python -m pclm replay --input margins.npz --key raw_margin --bank 0 \
  --drop-global --output bank0_map.npz
```

`replay` expects exactly nine local views by default. It never silently mixes a
global view into the nine-window map. The `global` ablation uses direct bilinear
interpolation; it has no inter-window fusion. Fixed-grid Gaussian weights use
`xi = 2*(j+0.5)/g - 1` and `exp(-(xi_x**2+xi_y**2)/(2*0.5**2))`; weights,
products, and sequential window sums use FP32. `P_U` uses exact score ties, and
all metrics exclude mask value 255. Public readout inputs are checked with
explicit `ValueError`, including under `python -O`: grids must be finite,
footprints must match, and the windows must cover every canvas pixel. Only
`fusion="gaussian"` and `fusion="mean"` are accepted. Sigma is used only when
Gaussian fusion is actually applied; mean fusion and direct global
interpolation do not require a Gaussian width. Evaluation requires at least
one known foreground pixel; all-background and all-ignore masks are rejected.

Version 0.3.1 updates the numerical default of the earlier implementation at
`b092631c54a109568502dea9410cacda4dce16d9` to match the current method.
`PROVENANCE.md` identifies the retained code and canonical readout;
`CHECKS.json` records the source and installed-package checks.

### Primary archive arithmetic replay

Some large logical ZIP archives in the public Google Drive data folder
(<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>)
are stored as numbered binary parts; use `ARCHIVES.json` and `restore_data.py`
per `DATA_README.txt` to reconstruct split logical ZIPs before unzipping the
primary archive into `data/current_results`. After unpacking
`PCLM_Current_Results.zip` into a local relative directory such as
`data/current_results`, run the primary-cohort arithmetic replay from the
complete source checkout (not an arbitrary installed-wheel directory):

```bash
python -m benchmarks.prepare_primary \
  --input data/current_results/experiments/pclm_primary_upgrade_20261204/main_comparisons/metrics.npz \
  --output outputs/primary_inputs
OPENBLAS_NUM_THREADS=1 python -m benchmarks.aggregate \
  --metrics outputs/primary_inputs/metrics.csv \
  --groups outputs/primary_inputs/groups.csv \
  --comparisons outputs/primary_inputs/comparisons.json \
  --output outputs/primary_tables
```

This no-strata example yields four dataset groups plus VOC, COCO, and ADE20K
canvas-area `<0.5%` groups, while COCO native-area strata, ADE20K valid-area
strata, and all four S12 bins require separately aligned groups or metadata.
It intentionally omits `--strata` because `PCLM_Current_Results.zip` does not
include a standalone strata NPZ; any separately prepared strata file must carry
matching `dataset`, `image_id`, and `class_name` arrays in identical query
order. See [benchmarks/README.md](benchmarks/README.md) for schema details,
protocol CSV mappings, and replay boundaries.


## v0.3.1 precision policy and validation scope

CLI model construction and `PCLM.from_checkpoint()` apply the same declared Torch
backend policy in the shared encoder constructor: CUDA matrix-multiplication
TF32 is disabled and cuDNN TF32 is enabled by the default configuration. These
are process-wide Torch settings. The constructor applies them before loading
weights, including when the host process starts with the opposite settings.
Direct encoder construction accepts an explicit `precision` mapping; omitted
values use the same defaults. Feature-only `fit`, `localize`, and cached `replay`
use NumPy and do not change Torch backend settings.

Version 0.3.1 changes this precision-policy plumbing and no score, prototype,
interpolation, weighting, or metric formula. The current source and installed-package checks are recorded in `CHECKS.json`.
Earlier implementation history remains available through Git commits.

## v0.3.4 output handling and manuscript index

Version 0.3.4 makes `benchmarks.aggregate` write a fixed-header, zero-row
`paired_ci.csv` when the comparison list is empty, replacing any interval rows
from a previous run in the same output directory. Nonempty statistical outputs
and the PCLM inference and metric formulas are unchanged. `CHECKS.json` separates
this revision's checks from the preserved v0.3.3 test record; see `CHANGELOG.md`.

## API precision and current table coverage

Version 0.3.3 applies the declared FP32 scoring policy to explicitly supplied
centers before the two dot products, including FP64 arrays and nested lists.
Fitted centers and CLI centers were already FP32; their arithmetic is unchanged.
Per-support epsilon normalization and the final class-mean rejection policy are
unchanged. `CHECKS.json` records regression comparisons with v0.3.2.

The current computational coverage index in
[benchmarks/TABLE_COVERAGE.csv](benchmarks/TABLE_COVERAGE.csv) follows the
9 December revised manuscript: 11 main tables and 40 supplementary tables.
The unchanged 8 December 53-table index is retained in
[benchmarks/historical/TABLE_COVERAGE_20261208.csv](benchmarks/historical/TABLE_COVERAGE_20261208.csv).
Current Supplementary Table S11 (historical S12) contains PCLM
relative-canvas-area bins and needs explicit area-bin groups; the primary
comparison adapter does not construct all four bins. `TABLE_COVERAGE.csv`
distinguishes available calculations from missing experiment runners and
upstream inputs. It is separate from the 51-table data-source index
`TABLE_DATA_INDEX.csv`. The display crosswalk and source snapshots are packaged
in `PCLM_Manuscript_Index_Revision_20261209.zip`; `TABLE_CROSSWALK.json/csv`
inside that ZIP maps historical table identities to the revised display. The
data entry point is the
[public Google Drive data folder](https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1).
Availability of archived outputs does not add missing inference runners to the
wheel or imply that every historical confidence interval is reproduced by the
primary replay preset.

## Data availability

The study's generated experimental data (2026-12-08 data release; no DOI
assigned; v0.3.3 computational baseline commit
`f658a9ed933d06d338cc424817afedf1af7aeb07`) are publicly available in a Google
Drive folder at
<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>.
Logical archives distributed in that folder include the three preserved original
archives (`PCLM_Current_Results.zip`, `Additional_Readout_Results.zip`, and
`PCLM_Completed_Experiments_20261205.zip`), the current table/figure/protocol
addendum (`PCLM_Current_Patch_and_Figures_20261208.zip`), protocol manifests
(`Protocol_Manifests.zip`), historical family aggregates
(`PCLM_Historical_Aggregates_20261208.zip`), and 37 separately enumerated
prediction archives (`PCLM_Predictions_*.zip`), alongside top-level
`DATA_README.txt`, `ARCHIVE_INVENTORY.json`, `ARCHIVES.json`, `restore_data.py`,
`SHA256SUMS`, `TRANSPORT_SHA256SUMS`, `TABLE_DATA_INDEX.json`,
`TABLE_DATA_INDEX.csv`, and `FIGURE_DATA_INDEX.json`. The current display index
maps 51 tables (11 main and 40 supplementary) and seven figures. The separate
`PCLM_Manuscript_Index_Revision_20261209.zip` adds the revised display index and
historical-to-current crosswalk to the 46 preserved logical archives, giving
47 logical ZIPs in the revised distribution. All 46 original ZIPs, including
`Protocol_Manifests.zip` and the December 8 patch ZIP, retain their original
bytes and internal documentation. This index revision does not rerun any
experiment or replace the original 53-table index inside historical archives.
Default PCLM results (unsmoothed bilinear score reconstruction
and normalized Gaussian fusion, `sigma=0.5`) remain clearly distinguished from
historical and alternative readouts. Archived prediction grids are generated
study outputs rather than intermediate feature tensors or source datasets, and
do not supply every heatmap or a complete feature cache. Obtain original
third-party benchmark images and annotations (PASCAL VOC, COCO, ADE20K,
Oxford-IIIT Pets, and CUB-200-2011) from their official dataset providers, and
load OpenAI CLIP model checkpoints from a local path.

Large logical ZIPs may use mixed-size binary parts, including adaptive 16 MiB
segments such as `.part001.seg001` or `.zip.seg001`. Reconstruct them using
`restore_data.py` and the exact part order in `ARCHIVES.json`, not filename
sorting; follow the current `DATA_README.txt` in the data folder.
