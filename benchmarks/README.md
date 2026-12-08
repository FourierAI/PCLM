# Experiment calculation tools

Run these commands from the source checkout after installing the package's
dependencies. `benchmarks/` is a source tool directory, not an installed console
command. It contains executable support-order, aggregation, interval, and table
export code. It does not contain research images, masks, query IDs, support IDs,
cached scores, or result arrays. The study's generated research data remain
scheduled for release after publication.

The core package runs the default ViT-B/16 RGB localization pipeline. These tools
extend it from single-query metrics to explicit experiment tables. They do not
implement the seven external baseline encoders, every ablation, the ViT-L/14
extraction path, or GPU runtime profiling. Obtain official baseline code and
weights independently and retain its identity/settings in the supplied metric
file. `TABLE_COVERAGE.csv` lists the exact coverage and missing upstream stage
for every main/supplement table. A statistical calculation being supported does
not mean its model outputs have been reproduced from RGB.

The v0.3.3 index follows the 8 December manuscript: 11 main tables and 42
supplementary tables. It includes the foreground-pooling and compact-readout
main tables, plus the native-rescaling and full global-resolution supplementary
tables. Their missing experiment runners remain explicit in the index.

## 1. Canonical masks and fixed support orders

Use `python -m pclm convert-mask --help` for VOC semantic, ADE20K semantic,
and Pets trimap conversion. Already canonical 0/1/255 masks can be evaluated
directly without conversion. In particular ADE20K label 0 is ignored
and a target may be the union of several IDs. Do not pass ADE20K raw labels
straight to the generic `evaluate --class-id` convenience path. COCO masks must
be constructed from the union of all stored positive-area, nonempty target
segmentations, including crowds; COCO's native-size stratum is a separate
non-crowd annotation-area label and must not change the evaluation mask. CUB
provider masks use intensity >=128 as foreground. COCO annotation decoding and
CUB mask extraction are not implemented here.

To construct nested support banks, prepare a CSV with columns
`class_name,image_id,eligible`. Include every native class-present candidate
before development exclusions, with exactly one record per class/parent.
`eligible` is 0 or 1 and must be computed from masks without model scores: both
known foreground and known background must remain under the chosen preprocessing.
The study's K=20 extension checks this after nearest resizing to 224 x 224.
Prepare an exclusions JSON with both lists:

```json
{"exclude_before": ["development-parent"], "exclude_after": ["query-parent"]}
```

These are schema examples, not the study's parent IDs. For exact replay, use the
actual development manifests: the 60-parent split is excluded before permutation;
the window-development/query parents are excluded after permutation. Eligibility
filtering is also after permutation. A single NumPy generator per seed traverses
lexicographically ordered classes, permuting sorted class-present parents. All K
values take prefixes of the same filtered full permutation. Thus K=20 extends
the order without resampling K=5 or K=10. The exact development manifests are
required to regenerate the study's IDs; a fresh arbitrary split is a new experiment.

```bash
python -m benchmarks.supports sample --candidates candidates.csv \
  --exclusions exclusions.json --seeds 11 23 37 53 71 --K 1 2 5 10 20 \
  --output outputs/support_orders.csv
python -m benchmarks.supports validate --input outputs/support_orders.csv
```

The output columns are `bank,class_name,K,rank,image_id`. `validate` also accepts
independently supplied ordered manifests in that schema and rejects incomplete,
repeated, or non-nested prefixes. Resolve selected IDs to local image and
canonical-mask paths in the core `build-supports` manifest; run it separately
for each bank/class/K. The sampler does not infer dataset paths or download data.

## 2. Per-query, per-bank metrics

Create a long CSV with columns
`dataset,image_id,class_name,method,bank,AP,P_U,IoU0` (additional supported metric
columns: `P_first,AUROC,Dice0,IoU_oracle`). The core evaluator supplies
`AP,P_U,IoU0,P_first`; additional metrics must come from a declared upstream
evaluator. All metric values are finite **fractions in [0,1]**, not percentages.
There is one row per query/method/bank. Put an empty bank for deterministic text
methods, once per query; do not replicate them over the five PCLM bank labels.
For support methods, every query must have the same complete set of bank labels.
The tool rejects duplicate records, missing banks, and undefined metric values.

Create `groups.csv` with `group,dataset,image_id,class_name`. It explicitly lists
the queries in each cohort. A query may occur in several different groups; it
may not occur twice in the same group. Every supplied method must cover every
query in every selected group; no intersection or silent row dropping occurs.
Use separate runs for experiments with different method/cohort coverage.

For the main comparison, primary groups contain all fixed small queries for each
dataset, and tiny groups use canvas area <0.5%. The optional COCO native groups
partition the same COCO queries by non-crowd instance annotation area, not bounding
box area. ADE20K valid-area groups use foreground divided by nonignored area.

Supplementary Table S12 (`table04_full.tex`) instead contains PCLM-only results
in four relative-canvas-area bins: `<0.5%`, `[0.5,1)%`, `[1,2)%`, and `[2,5)%`.
Construct these dataset/area-bin groups explicitly from the saved canvas
foreground fraction, retaining only the fixed positive `<5%` cohort; the first
bin is `0 < area_fraction < 0.005`, followed by `[0.005,0.01)`, `[0.01,0.02)`,
and `[0.02,0.05)`. Use the generic aggregation command with an empty comparison
list (`[]`) for the table's descriptive means. `prepare_primary` does not emit
the latter three bins. The matched tiny/native comparator table is main Table
VII, and is a separate primary-adapter calculation.

## 3. Explicit paired contrasts and multiplicity

`comparisons.json` is a list. Each entry names a group, reference, comparator,
metrics, and the total number of tests in the **whole declared family**, including
tests in other groups:

```json
[
  {"group": "voc", "reference": "PCLM", "comparator": "CLIP_Surgery",
   "metrics": ["AP", "P_U", "IoU0"], "family_tests": 12}
]
```

The sign is **reference minus comparator**. The value 12 above is not inferred
from three visible metrics: in the primary protocol each metric has its own
family of three matched-grid comparators x four datasets. The other primary
families, also separately per metric, are:

| Family | Tests |
|---|---:|
| Matched-grid comparators, four full small cohorts | 12 |
| Raw-native LeGrad, four full small cohorts | 4 |
| Matched-grid comparators, five tiny/native strata | 15 |
| Raw-native LeGrad, five tiny/native strata | 5 |
| Four comparators, two ADE20K valid-area strata | 8 |

Do not reuse these sizes for different ablations. Supply the family size stated
in the relevant experiment protocol, including contrasts not displayed in a
particular table. Reference directions likewise must be explicit; bandwidth
comparisons use alternative minus sigma=0.5, while external comparisons use
PCLM minus the external method. For a difference-in-differences interaction,
construct the per-query contrast before calling `paired_intervals`; subtracting
two separately computed confidence intervals is invalid.

```bash
OPENBLAS_NUM_THREADS=1 python -m benchmarks.aggregate \
  --metrics metrics.csv --groups groups.csv --comparisons comparisons.json \
  --output outputs/tables --draws 10000 --seed 20261204
```

Outputs are `summary_percent.csv`, `paired_ci.csv`, `summary.tex`,
`paired_ci.tex`, and `receipt.json` (input SHA256 hashes, settings, NumPy version).
The LaTeX files are neutral tabular exports, without automatic bolding across
different comparison protocols. The manuscript's composed table layout is not
regenerated automatically.

The summary mean averages all query/bank values. Bank SD is the sample SD
(`ddof=1`) of cohort means across the fixed banks, in percentage points. It is
blank for one fixed run, including deterministic baselines. Pairing first
averages banks **within each query**, then samples parent images with replacement,
retaining all class queries belonging to a sampled parent. Each resample divides
by the number of sampled queries, not the number of parents. Parent identity
includes the dataset. The RNG restarts at the declared seed per cohort. Intervals
are percentile intervals; Bonferroni changes quantile levels to .025/family_size
and 1-.025/family_size. Ten thousand draws can give limited adjusted-tail
precision for large families. These conditional intervals do not estimate
variation over arbitrary unseen support banks or remove configuration-selection
effects on previously explored cohorts.

The numerical replay guarantee is limited to the primary comparison protocol.
Some other study families use a continuously advanced RNG across cohorts rather
than restarting it, or use suite-specific missing-value rules (for example,
undefined AUROC for single-label masks in all-size analyses). This CLI does not
emulate those variants: it restarts the RNG per group and rejects nonfinite
metrics. Its generic interface can aggregate compatible supplied experiment
inputs, but is not an exact replay claim for every supplementary interval. Do
not silently drop undefined metrics or replace a suite's sampling policy with
this primary preset.

## 4. Adapter for primary archived arrays

The optional adapter reads an NPZ with:

- `dataset,image_id,class_name,area_fraction`: `[query]` metadata;
- `PCLM`: `[query,bank,metric]` fractions;
- `external`: `[query,method,metric]` fractions;
- `metrics,methods,seeds`: axis labels.

The comparator order is `CLIP_Surgery,Grad_ECLIP,LeGrad_summed_grid,LeGrad_raw_native`.
An optional strata NPZ must contain matching identity arrays in exactly the same
order, plus `only_native_small,contains_native_medium_or_large` boolean vectors
and/or `effective_area_fraction`. Missing strata are not guessed.

```bash
python -m benchmarks.prepare_primary --input primary_metrics.npz \
  --strata primary_strata.npz --output outputs/primary_inputs
OPENBLAS_NUM_THREADS=1 python -m benchmarks.aggregate \
  --metrics outputs/primary_inputs/metrics.csv \
  --groups outputs/primary_inputs/groups.csv \
  --comparisons outputs/primary_inputs/comparisons.json \
  --output outputs/primary_tables
```

The adapter emits the correctly signed primary comparisons and family sizes.
It exports AP, P_U, and IoU0 interval records present in the primary archive;
some stratum tables display only AP or P_U. Extra IoU0 records remain auxiliary
diagnostics, not additional manuscript claims or cross-method calibration.
It accepts only the fixed positive <5% canvas cohort. It does not select cohort
membership using scores and does not alter any saved method result. The actual
research archives are not bundled with this code.

## Verification scope

```bash
python -m unittest discover -s tests -p 'test_benchmark_tools.py' -v
```

Tests check unequal-size parent clusters against direct resampling, bank SD,
Bonferroni family handling, nested support orders, the CSV-to-table pipeline,
and failure on incomplete/duplicate/out-of-range data. Release validation also
compares the public calculation functions against the study's saved primary
query/bank arrays; this is an arithmetic replay, not a new encoder run. Dataset
licenses and official model/code licenses apply to independently acquired inputs.
