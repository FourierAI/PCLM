# Implementation provenance

Version 0.3.4 fixes empty-comparison CSV output in `benchmarks.aggregate`.
It builds on public commit `423e8248fbc12fdb5c66a5dca79d1dade4a89527`.
An empty comparison list now writes a fixed-header, zero-row `paired_ci.csv`,
replacing an earlier run's rows when an output directory is reused. The change
does not alter the inference implementation, statistical estimators, or metric
formulas. `CHECKS.json` distinguishes the checks actually run for v0.3.4 from
the complete preserved v0.3.3 check record, including its original timestamp.
The current coverage index follows the revised 9 December manuscript: 51 tables
(11 main and 40 supplementary). The original 53-row coverage CSV is retained
byte-for-byte in `benchmarks/historical/TABLE_COVERAGE_20261208.csv`. Display
index and crosswalk changes do not add experiment runners or alter archived
measurements.

## v0.3.3 computational baseline

Version 0.3.3 incorporates the 2026-12-08 code-review corrections.
It builds on verified v0.3.2 commit `79fae94c13f72b90a200ce7f1cb8636ada0322b2`, retaining
source-balanced prototype fitting and the two FP32 foreground/background dot
products.

The v0.3.3 revision converts explicitly supplied external centers to FP32
before scoring, then checks shape and finiteness. It accepts real arrays or
nested lists and rejects invalid inputs with `ValueError`. Fitted/CLI FP32
centers retain the existing operation order and outputs. Per-support epsilon
normalization and the final class-mean rejection policy are unchanged.
The v0.3.3 table coverage index covered all 11 main and 42 supplementary
tables in the 8 December manuscript. Its historical S12 (current S11)
relative-area table requires explicit four-bin group construction rather than
the primary-comparison adapter.

The default readout uses no patch-grid smoothing, PIL bilinear score
reconstruction, and normalized fixed Gaussian fusion with sigma 0.5.
`pclm/_readout.py` derives from the canonical numerical module below. The
2026-12-07 revision replaces assertion-based input checks with explicit errors;
it does not change the operation order of valid Gaussian or uniform readout.
The recorded SHA256 identifies the pre-validation canonical source, not the
current modified file:

- SHA256: `b93d8169741c13782cdd37c20b9e29b378f46e76a2d107c961ddccda613eb130`

Global inference uses direct bilinear projection. Historical nearest/coverage
primitives are explicit functions used by numerical tests; they are not the
default. RGB feature extraction performs the declared FP16-storage to
FP32-scoring roundtrip; feature APIs consume already prepared tokens.

The shared encoder constructor applies the configured Torch backend precision
policy for CLI, API and direct construction. `pyproject.toml` provides an
installable package, the `pclm` command and its packaged configuration.

The OpenAI CLIP model construction code in `pclm/_vendor/clip_model.py` is
included under its original MIT license in `pclm/_vendor/CLIP_LICENSE`.
The current loader uses the model constructor directly, so the earlier
repository-root `vendor/clip` tokenizer and download helpers are no longer
needed. The checkpoint is supplied locally and verified against the pinned
SHA256. No additional license is granted for original PCLM code.

`CHECKS.json` preserves the data-free source and installed-package tests for the
v0.3.3 computational baseline (`f658a9ed933d06d338cc424817afedf1af7aeb07`),
including v0.3.2 FP32-path comparisons, and `MANIFEST.sha256` covers packaged
release files except itself. The documentation-only update at `423e8248fbc12fdb5c66a5dca79d1dade4a89527`
synchronized public data-access links without changing the v0.3.3 implementation.
Version 0.3.4 adds the CSV-output fix described above. Generated experimental data from
this study (2026-12-08 data release; no DOI assigned)—including the three
preserved original archives, `PCLM_Current_Patch_and_Figures_20261208.zip`,
`Protocol_Manifests.zip`, `PCLM_Historical_Aggregates_20261208.zip`, 37
separately enumerated archived prediction-grid ZIPs (`PCLM_Predictions_*.zip`),
and top-level metadata and checksum files (`DATA_README.txt`,
`ARCHIVE_INVENTORY.json`, `SHA256SUMS`, `TABLE_DATA_INDEX.json/csv`, and
`FIGURE_DATA_INDEX.json`)—are publicly available in a Google Drive folder at
<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>.
The current `TABLE_DATA_INDEX.csv` maps 51 revised tables; the historical
53-table mapping is preserved separately.
`PCLM_Manuscript_Index_Revision_20261209.zip` packages the current source
snapshots and `TABLE_CROSSWALK.json/csv`, bringing the revised distribution to
47 logical ZIPs: 46 unchanged original archives and this one index archive.
The original 46 ZIPs and their internal READMEs are unchanged by this revision.
Original third-party benchmark images/annotations, CLIP weights, and unavailable
feature caches remain external dependencies. Availability of archived outputs
does not add missing inference runners to the wheel. The historical and current
checks do not constitute a new GPU or full-benchmark rerun.


## 2026-12-07 review corrections

- Explicit runtime contracts reject invalid fusion names under both ordinary
  Python and `python -O`, nonfinite raw scores, malformed view footprints, and
  incomplete canvas coverage. Uniform fusion no longer constructs unused
  Gaussian weights.
- Replay checks bank bounds and tensor rank before slicing. Evaluation emits a
  clear error for masks without known foreground and reports both the known-pixel
  and full-canvas foreground fractions.
- Class means below the `1e-12` normalization stabilizer are rejected. For valid
  nondegenerate supports, the original two center-normalization passes and
  FP32 operation order remain intact.
- `convert-mask` explicitly maps original VOC, ADE20K, and Oxford-IIIT Pets
  annotations to 0/1/255; generic `prepare_mask(..., class_id=...)` retains its
  existing VOC-like semantics. ADE20K union labels and void handling are
  documented rather than inferred.
- `benchmarks/README.md` documents the separate reproducibility utilities,
  supplied protocol metadata, and inputs still required. No generated benchmark
  results, original dataset images, or new license grant are added by these fixes.

The 2026-12-07 regression checks compared normal numerical paths against the verified public
commit `1d4214553c968fec8156c08da3200946c9779690`; the historical v0.3.3 record in
`CHECKS.json` retains the subsequent source and installed-package results. These are data-free correctness checks,
not a rerun of the neural encoder or paper's full experiments.
