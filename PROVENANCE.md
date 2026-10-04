# Source provenance

The standalone entry point consolidates these existing project components:

| Component | Original source |
| --- | --- |
| Frozen CLIP model and feature projection | `src/clip_interpretability/models/generic_class_center_clip.py` |
| Soft masks and source-balanced prototypes | `src/clip_interpretability/methods/class_prototypes.py` |
| View geometry and coverage mean | `src/clip_interpretability/methods/sliding_overlap.py` |
| Pixel AP | `src/clip_interpretability/evaluation/localization_metrics.py` |
| Standalone input path and FP16 feature roundtrip | `scripts/infer_protozoom.py` |
| OpenAI CLIP loader, architecture, tokenizer, and license | `docs/research/cci_idea/pilot/vendor/` |

`ProtoZoom` and `P` are historical project identifiers for the corresponding
PCLM implementation. The public-facing module is named `pclm`.

The model module preserves the existing model execution, with its vendor and
checkpoint paths adapted to this package. The numerical module removes unrelated
comparators while preserving the PCLM operations. The CLI separates support
construction from query inference and adds evaluation of local score/mask pairs.

The official CLIP checkpoint SHA-256 is
`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.
It is a required input and is not bundled.

See `CHECKS.json` for the results of the release checks. GPU feature extraction
and a fresh installation have not been rerun for this extraction.
