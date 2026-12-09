# Experiment calculation tools

Run these commands from the source checkout after installing the package's
dependencies. `benchmarks/` is a source tool directory, not an installed console
command. It contains executable support-order, aggregation, interval, and table
export code; it does not bundle dataset files or archived experiment outputs.
The study's generated experimental data (2026-12-08 data release; no DOI
assigned; v0.3.3 computational baseline commit
`f658a9ed933d06d338cc424817afedf1af7aeb07`)—including the three preserved
original archives (`PCLM_Current_Results.zip`, `Additional_Readout_Results.zip`,
and `PCLM_Completed_Experiments_20261205.zip`), the current table/figure/protocol
addendum (`PCLM_Current_Patch_and_Figures_20261208.zip`), protocol manifests
(`Protocol_Manifests.zip` with support IDs, development splits, exclusions,
category mappings, COCO strata, and realized five-bank summaries), historical
family aggregates (`PCLM_Historical_Aggregates_20261208.zip`), 37 separately
enumerated archived prediction-grid ZIPs (`PCLM_Predictions_*.zip`), and
top-level `DATA_README.txt`, `ARCHIVE_INVENTORY.json`, `ARCHIVES.json`,
`restore_data.py`, `SHA256SUMS`, `TRANSPORT_SHA256SUMS`,
`TABLE_DATA_INDEX.json/csv`, and `FIGURE_DATA_INDEX.json`—are publicly available
in a Google Drive folder at
<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>.
Original third-party benchmark images and masks, CLIP and external baseline
weights, and unavailable intermediate feature caches remain external
dependencies; archived prediction grids are generated outputs rather than
feature tensors or original dataset files.

The core package runs the default ViT-B/16 RGB localization pipeline. These tools
extend it from single-query metrics to explicit experiment tables. They do not
implement the seven external baseline encoders, every ablation, the ViT-L/14
extraction path, or GPU runtime profiling, and availability of archived outputs
does not add missing inference runners to the wheel. Obtain official baseline
code and weights independently and retain their identity/settings in the
supplied metric file. `TABLE_COVERAGE.csv` lists the exact computational
coverage and missing upstream stage for every main/supplement table; it is
separate from the current 51-table data-source index `TABLE_DATA_INDEX.csv` in the
[public Google Drive data folder](https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1).
A statistical calculation being supported or an archived metric array being
available does not mean its model outputs have been reproduced from RGB.

The v0.3.4 computational index follows the revised 9 December manuscript:
11 main tables and 40 supplementary tables. The unchanged historical 53-table
index is retained in `historical/TABLE_COVERAGE_20261208.csv`. The separate
`PCLM_Manuscript_Index_Revision_20261209.zip` contains current source snapshots
and `TABLE_CROSSWALK.json/csv`, relating the original table identities to the
revised display. This one index ZIP supplements the 46 unchanged original
archives; their bytes and internal READMEs are preserved. Missing upstream
experiment runners and stage boundaries remain explicit in `TABLE_COVERAGE.csv`, and
historical or alternative readout archives (`Additional_Readout_Results.zip` and
historical families in `PCLM_Historical_Aggregates_20261208.zip`) remain distinct
from default PCLM results (unsmoothed bilinear reconstruction and normalized
Gaussian fusion, `sigma=0.5`).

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

The released `Protocol_Manifests.zip` includes root-level `support_banks_K5.csv`
with columns `seed,class_name,rank,image_id,mask_sha256` (500 rows covering
ranks 1–5 and bank seeds 11, 23, 37, 53, and 71). Because
`benchmarks.supports validate` expects `bank,class_name,K,rank,image_id`, do not
pass the raw protocol CSV unchanged; map `seed` to `bank`, assign `K=5`, and
retain `class_name`, `rank`, and `image_id` (leaving `mask_sha256` as provenance
in the original manifest). No built-in CSV converter command is shipped for that
reformatting step.

## 2. Per-query, per-bank metrics

Create a long CSV with columns
`dataset,image_id,class_name,method,bank,AP,P_U,IoU0` (additional supported metric
columns: `P_first,AUROC,Dice0,IoU_oracle`). The core evaluator supplies
`AP,P_U,IoU0,P_first`; additional metrics must come from a declared upstream
evaluator. All metric values are finite **fractions in [0,1]**, not percentages.
Do not pass aggregate percentage summary files from `Protocol_Manifests.zip`
(such as `fixed_bank_primary_metrics.csv`) to `benchmarks.aggregate`; it
requires fractional per-query records.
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
With an empty comparison list (`[]`), `paired_ci.csv` contains its fixed header
and no data rows, including when the output directory contains an earlier run.
The empty CSV agrees with the empty interval table and `paired_rows: 0` receipt.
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
this primary preset. Public access to archived experiment arrays does not change
this boundary: reproducing a non-primary suite still requires that suite's exact
query identities, reference directions, RNG policy, missing-value rule, and
declared family size.

## 4. Adapter for primary archived arrays

The optional adapter reads an NPZ with:

- `dataset,image_id,class_name,area_fraction`: `[query]` metadata;
- `PCLM`: `[query,bank,metric]` fractions;
- `external`: `[query,method,metric]` fractions;
- `metrics,methods,seeds`: axis labels.

The comparator order is `CLIP_Surgery,Grad_ECLIP,LeGrad_summed_grid,LeGrad_raw_native`.
In the public Google Drive data folder
(<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>),
the logical archive `PCLM_Current_Results.zip` contains the primary archive at
`experiments/pclm_primary_upgrade_20261204/main_comparisons/metrics.npz`
(5,047 queries, 5 bank seeds, 4 methods, 4 metrics). No standalone strata NPZ is
included in `PCLM_Current_Results.zip`.

Some large logical ZIP archives in that folder are stored as numbered binary
parts, including adaptive 16 MiB segments such as `.part001.seg001` or
`.zip.seg001`; use `ARCHIVES.json` and `restore_data.py` per `DATA_README.txt`
to reconstruct them in manifest order, not filename order. Reconstruct split
logical ZIPs before unzipping the primary archive into
`data/current_results`. After unpacking `PCLM_Current_Results.zip` into a local
relative directory such as `data/current_results`, run the primary-cohort
arithmetic replay from the complete source checkout (not an arbitrary
installed-wheel directory), omitting `--strata`:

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

This no-strata replay yields four dataset groups plus VOC, COCO, and ADE20K
canvas-area `<0.5%` groups, while COCO native-area strata, ADE20K valid-area
strata, and all four S12 bins require separately aligned groups or metadata. An
optional `--strata <path.npz>` file may be passed only when constructed from
separately verified metadata (for example, `coco_native_strata.csv` in
`Protocol_Manifests.zip` or ADE20K valid-area records) and joined on all three
identity keys (`dataset`, `image_id`, `class_name`) in **identical query order**
to the metrics NPZ, plus `only_native_small`, `contains_native_medium_or_large`
boolean vectors and/or `effective_area_fraction`. Do not align COCO strata by
row number alone; missing strata are not guessed.

The adapter emits the correctly signed primary comparisons and family sizes.
It exports AP, P_U, and IoU0 interval records present in the primary archive;
some stratum tables display only AP or P_U. Extra IoU0 records remain auxiliary
diagnostics, not additional manuscript claims or cross-method calibration.
It accepts only the fixed positive <5% canvas cohort. It does not select cohort
membership using scores and does not alter any saved method result. The data
archives are not bundled inside the Python package; obtain them separately from
the public Google Drive data folder
(<https://drive.google.com/drive/folders/1EzVuJEEiyz3izpwyUf-iLe6dOXIf7aD1>).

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
