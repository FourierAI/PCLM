# Implementation provenance

Version 0.3.1 synchronizes the repository with the current PCLM implementation.
It builds on commit `b092631c54a109568502dea9410cacda4dce16d9`, retaining
source-balanced prototype fitting and the two FP32 foreground/background dot
products.

The default readout uses no patch-grid smoothing, PIL bilinear score
reconstruction, and normalized fixed Gaussian fusion with sigma 0.5.
`pclm/_readout.py` is an unchanged copy of the canonical numerical module:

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
