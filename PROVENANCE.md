# Implementation provenance

Version 0.3.2 incorporates the 2026-12-07 review corrections.
It builds on commit `1d4214553c968fec8156c08da3200946c9779690`, retaining
source-balanced prototype fitting and the two FP32 foreground/background dot
products.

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

`CHECKS.json` records data-free source and installed-package tests for this
synchronization. `MANIFEST.sha256` covers all current tracked files except
itself. Research data remain scheduled for public release after publication.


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

Regression checks compare normal numerical paths against the verified public
commit `1d4214553c968fec8156c08da3200946c9779690`; `CHECKS.json` records the final
source and installed-package results. These are data-free correctness checks,
not a rerun of the neural encoder or paper's full experiments.
