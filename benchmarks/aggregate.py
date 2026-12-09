"""Aggregate explicit query/bank CSVs; see benchmarks/README.md for schemas."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .statistics import bank_summary, paired_intervals


KEY = ("dataset", "image_id", "class_name")
METRIC_FIELDS = ("AP", "P_U", "IoU0", "P_first", "AUROC", "Dice0", "IoU_oracle")
PAIRED_CI_FIELDS = ("group", "queries", "parents", "reference", "comparator", "metric",
                    "delta_pp", "CI95_lo_pp", "CI95_hi_pp", "family_tests",
                    "adjusted_coverage_percent", "adjusted_CI_lo_pp", "adjusted_CI_hi_pp")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV must have unique column names")
        return list(reader)


def write_csv(path, records, fieldnames=None):
    if not records and fieldnames is None:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]) if fieldnames is None else fieldnames)
        writer.writeheader()
        writer.writerows(records)


def query_key(row):
    try:
        key = tuple(row[k] for k in KEY)
    except KeyError as exc:
        raise ValueError(f"missing query identity field: {exc}") from exc
    if not all(isinstance(s, str) and s for s in key):
        raise ValueError("dataset, image_id and class_name must be nonempty strings")
    return key


def load_metrics(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError("empty metric file")
    metrics = [m for m in METRIC_FIELDS if m in rows[0]]
    if not metrics:
        raise ValueError("no recognized metric column; use fractional AP/P_U/IoU0/etc.")
    result = {}
    for row in rows:
        key = query_key(row)
        if not row.get("method") or "bank" not in row:
            raise ValueError("every metric row needs method and bank (empty for deterministic methods)")
        record = result.setdefault(row["method"], {}).setdefault(key, {})
        if row["bank"] in record:
            raise ValueError(f"duplicate query/method/bank record: {key}, {row['method']}, {row['bank']}")
        values = np.array([float(row[m]) for m in metrics], dtype=np.float64)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("metrics must be finite fractions in [0,1]; missing values are not dropped")
        record[row["bank"]] = values
    for method, queries in result.items():
        bank_sets = {tuple(sorted(banks)) for banks in queries.values()}
        if len(bank_sets) != 1:
            raise ValueError(f"inconsistent support-bank coverage for {method}")
        banks = next(iter(bank_sets))
        if "" in banks and len(banks) != 1:
            raise ValueError(f"cannot mix deterministic and support-bank rows for {method}")
    return metrics, result


def load_groups(path):
    groups = {}
    for row in read_csv(path):
        if not row.get("group"):
            raise ValueError("group must be nonempty")
        key = query_key(row)
        members = groups.setdefault(row["group"], [])
        if key in members:
            raise ValueError(f"duplicate query in group {row['group']}: {key}")
        members.append(key)
    if not groups:
        raise ValueError("no groups supplied")
    return groups


def matrix(data, method, members, metric_index):
    if method not in data:
        raise ValueError(f"unknown method: {method}")
    missing = set(members) - set(data[method])
    if missing:
        raise ValueError(f"{method} lacks {len(missing)} selected queries; no implicit intersection is used")
    banks = sorted(data[method][members[0]])
    return np.array([[data[method][q][b][metric_index] for b in banks] for q in members])


def summarize(metric_path, group_path, comparison_path, output, *, draws=10000, seed=20261204):
    metrics, data = load_metrics(metric_path)
    groups = load_groups(group_path)
    specifications = json.loads(Path(comparison_path).read_text())
    if not isinstance(specifications, list):
        raise ValueError("comparisons JSON must be a list")
    for spec in specifications:
        if spec.get("group") not in groups:
            raise ValueError(f"unknown comparison group: {spec.get('group')}")
        if not spec.get("metrics") or not set(spec["metrics"]) <= set(metrics):
            raise ValueError("each comparison must name available metrics")
        if not isinstance(spec.get("family_tests"), int) or spec["family_tests"] < 1:
            raise ValueError("each comparison needs an explicit positive integer family_tests")
    summary, intervals = [], []
    for group, members in groups.items():
        parents = [json.dumps(q[:2], ensure_ascii=False) for q in members]
        # Every supplied method must cover every selected query. Run separate
        # invocations for experiments with genuinely different cohort coverage.
        present_methods = list(data)
        for method in present_methods:
            for j, metric in enumerate(metrics):
                values = matrix(data, method, members, j)
                mean, sd = bank_summary(values)
                summary.append(dict(group=group, queries=len(members), parents=len(set(parents)),
                    method=method, metric=metric, mean_percent=mean, bank_sd_pp=sd,
                    banks=values.shape[1]))
        requested = [s for s in specifications if s["group"] == group]
        contrasts, labels, families = [], [], []
        for spec in requested:
            for metric in spec["metrics"]:
                j = metrics.index(metric)
                a = matrix(data, spec["reference"], members, j).mean(axis=1)
                b = matrix(data, spec["comparator"], members, j).mean(axis=1)
                contrasts.append(a - b)
                labels.append((spec, metric))
                families.append(spec["family_tests"])
        if contrasts:
            computed = paired_intervals(np.stack(contrasts, axis=1), parents, families,
                                        draws=draws, seed=seed)
            for (spec, metric), row in zip(labels, computed):
                intervals.append(dict(group=group, queries=len(members), parents=len(set(parents)),
                    reference=spec["reference"], comparator=spec["comparator"], metric=metric, **row))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary_percent.csv", summary)
    # Write the schema even with no comparisons, replacing any previous results.
    write_csv(output / "paired_ci.csv", intervals, fieldnames=PAIRED_CI_FIELDS)
    export_tables(summary, intervals, output)
    receipt = dict(draws=draws, seed=seed, input_sha256={str(Path(p).name):
        hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [metric_path, group_path, comparison_path]},
        summary_rows=len(summary), paired_rows=len(intervals),
        uncertainty="parent-image cluster percentile intervals conditional on supplied fixed banks and cohorts",
        direction="reference minus comparator", metric_units="input fractions; output percentages/percentage points",
        multiple_testing="Bonferroni family sizes supplied explicitly; no post-selection guarantee",
        software={"numpy": np.__version__})
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return summary, intervals


def latex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in str(value))


def export_tables(summary, intervals, output):
    """Neutral tabular exports: no inferred rankings or cross-protocol boldface."""
    lines = [r"\begin{tabular}{llll}", r"Group & Method & Metric & Mean (\%) / bank SD (pp) \\", r"\hline"]
    for r in summary:
        value = f"{r['mean_percent']:.2f}"
        if r["bank_sd_pp"] is not None:
            value += rf" $\pm$ {r['bank_sd_pp']:.2f}"
        lines.append(" & ".join([latex_escape(r[k]) for k in ["group", "method", "metric"]] + [value]) + r" \\")
    lines.append(r"\end{tabular}")
    (output / "summary.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{lllll}", r"Group & Reference $-$ comparator & Metric & $\Delta$ (pp) & Adjusted CI (pp) \\", r"\hline"]
    for r in intervals:
        lines.append(" & ".join([latex_escape(r['group']), latex_escape(r['reference']) + " $-$ " + latex_escape(r['comparator']),
            latex_escape(r['metric']), f"{r['delta_pp']:.3f}",
            f"[{r['adjusted_CI_lo_pp']:.3f}, {r['adjusted_CI_hi_pp']:.3f}]"]) + r" \\")
    lines.append(r"\end{tabular}")
    (output / "paired_ci.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["metrics", "groups", "comparisons", "output"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    try:
        summarize(args.metrics, args.groups, args.comparisons, args.output, draws=args.draws, seed=args.seed)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
