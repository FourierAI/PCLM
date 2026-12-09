# Changelog

## 0.3.4 — 2026-12-09

- An empty comparison list now produces a fixed-header, zero-row `paired_ci.csv`,
  replacing stale confidence intervals when an aggregation output directory is
  reused. Fresh empty-comparison runs produce the same schema.
- A regression test runs a nonempty comparison followed by an empty comparison
  in the same directory, and checks a fresh empty-comparison run as well.
- The computational coverage index follows the revised 51-table manuscript
  (11 main and 40 supplementary tables). The historical 53-table coverage CSV
  is preserved byte-for-byte under `benchmarks/historical/`; the separate
  manuscript index archive provides the old-to-current display crosswalk.
- Nonempty statistical outputs, inference code, metric formulas, configuration,
  and published experimental arrays remain unchanged. No new GPU experiment or
  full benchmark was run. `CHECKS.json` identifies this revision's checks and
  preserves the previous release's check record separately.

The source baseline is public commit
`423e8248fbc12fdb5c66a5dca79d1dade4a89527` (v0.3.3 plus data-access documentation).
The v0.3.3 computational baseline remains
`f658a9ed933d06d338cc424817afedf1af7aeb07`; earlier implementation and table-coverage
changes are described in `PROVENANCE.md` and `README.md`.
