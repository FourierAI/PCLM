# PCLM

PCLM localizes a requested class with frozen CLIP features, foreground–background
support prototypes, and overlapping local views. This package provides support
construction, image inference, and pixel average precision evaluation from local
files. It accompanies the revised manuscript.

## Setup

Run the commands below from this directory, using Python 3.12. Install the
dependencies into an environment with the appropriate CPU or CUDA PyTorch build:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pclm --help
```

The requirements record the existing research environment. Fresh dependency
installation is a separate step; the numerical checks use only NumPy, SciPy,
Pillow, and scikit-learn.

The OpenAI CLIP loader used by the project is included in `vendor/`, with its
original MIT license. Obtain the official **ViT-B/16** checkpoint through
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
mask, add `"class_id": 9` (for example) to its support record. The configured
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

## 3. Evaluate pixel AP

```bash
python -m pclm evaluate \
  --score outputs/chair_heatmap.npz --mask /path/to/query_mask.png \
  --output outputs/chair_metrics.json
```

Evaluation uses nearest mask resizing, excludes ignored pixels, and uses
scikit-learn's threshold-grouped average precision so equal-score pixels are
handled together. For a semantic mask, supply `--class-id`. To evaluate a set,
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
The report contains per-query AP and its arithmetic mean, in both fraction and
percentage units. Benchmark support-bank averaging, dataset mappings, and
bootstrap confidence intervals belong to the experiment protocol and are not
computed by this single-bank evaluator.

## Numerical protocol

- OpenAI CLIP ViT-B/16 is frozen and executed in FP32 through transformer block 9.
  Patch tokens are passed through CLIP's final layer normalization and projection,
  then normalized. Features make the paper's FP16-storage → FP32-scoring roundtrip.
- Supports are warped to 224 × 224. Soft foreground/background weights are the
  known-pixel fractions inside each patch. The two region means are normalized
  per support, averaged equally across supports, and normalized again.
- Queries first become a shared 224 × 224 canvas. Nine 112 × 112 windows at stride
  56 are independently resized and encoded. Their contrast scores receive a
  3 × 3 mean filter with nearest boundary padding, nearest projection, and an
  arithmetic mean over the views covering each canvas pixel.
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
Dataset images, annotations, trained weights, cached features, and historical
benchmark arrays are separate resources. The release checks validate the
numerical extraction; they do not constitute a new run of the paper benchmark.
The original PCLM code does not include an additional license grant. The
included third-party CLIP code retains its MIT license in `vendor/CLIP_LICENSE`.
