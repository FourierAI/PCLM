"""Convert archived primary-comparison NPZ arrays into explicit CSV inputs.

No benchmark data are bundled. This adapter supports the documented array
schema, including independently generated arrays with the same schema.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .aggregate import write_csv


def prepare(source, output, strata=None):
    with np.load(source, allow_pickle=False) as archive:
        z = {k: archive[k] for k in archive.files}
    required = ["dataset", "image_id", "class_name", "area_fraction", "PCLM",
                "external", "metrics", "methods", "seeds"]
    if any(k not in z for k in required):
        raise ValueError("archive requires " + ", ".join(required))
    n, banks, metrics = z["PCLM"].shape
    methods = z["methods"].astype(str).tolist()
    names = z["metrics"].astype(str).tolist()
    if len(names) != metrics or len(z["seeds"]) != banks or z["external"].shape != (n, len(methods), metrics):
        raise ValueError("inconsistent primary/external/metric/bank dimensions")
    if n < 1 or banks < 1 or len(set(z["seeds"].tolist())) != banks:
        raise ValueError("need nonempty query/bank dimensions and unique bank seeds")
    if any(z[k].shape != (n,) for k in ["dataset", "image_id", "class_name", "area_fraction"]):
        raise ValueError("query metadata must have shape [query]")
    if len(set(methods)) != len(methods) or "PCLM" in methods or len(set(names)) != len(names):
        raise ValueError("method and metric labels must be unique; external cannot be named PCLM")
    if not {"AP", "P_U", "IoU0"} <= set(names):
        raise ValueError("primary adapter requires AP, P_U and IoU0 metric columns")
    identities = list(zip(z["dataset"].astype(str), z["image_id"].astype(str), z["class_name"].astype(str)))
    if len(set(identities)) != n:
        raise ValueError("duplicate primary query identity")
    for key in ["PCLM", "external"]:
        if not np.isfinite(z[key]).all() or np.any((z[key] < 0) | (z[key] > 1)):
            raise ValueError("primary metrics must be finite fractions in [0,1]")
    if not np.all((z["area_fraction"] > 0) & (z["area_fraction"] < .05)):
        raise ValueError("primary adapter expects the frozen positive <5% canvas cohort")
    extra = {}
    if strata:
        with np.load(strata, allow_pickle=False) as archive:
            extra = {k: archive[k] for k in archive.files}
        for key in ["dataset", "image_id", "class_name"]:
            if key not in extra or not np.array_equal(z[key], extra[key]):
                raise ValueError("strata archive must match primary query identity and order exactly")
        for key in ["only_native_small", "contains_native_medium_or_large", "effective_area_fraction"]:
            if key in extra and extra[key].shape != (n,):
                raise ValueError(f"{key} must have shape [query]")
        if ("only_native_small" in extra) != ("contains_native_medium_or_large" in extra):
            raise ValueError("both COCO native partition flags must be supplied together")
        for key in ["only_native_small", "contains_native_medium_or_large"]:
            if key in extra and not np.isin(extra[key], [0, 1]).all():
                raise ValueError("native partition flags must be boolean or 0/1")
    records, groups = [], []
    group_families = {}
    for i in range(n):
        identity = {k: str(z[k][i]) for k in ["dataset", "image_id", "class_name"]}
        for b, seed in enumerate(z["seeds"]):
            records.append(dict(**identity, method="PCLM", bank=str(seed),
                                **dict(zip(names, z["PCLM"][i, b].tolist()))))
        for m, method in enumerate(methods):
            records.append(dict(**identity, method=method, bank="",
                                **dict(zip(names, z["external"][i, m].tolist()))))
        dataset = identity["dataset"]
        if dataset not in ["voc", "coco", "ade", "pets"]:
            raise ValueError("primary protocol supports only voc/coco/ade/pets")
        member_groups = [(dataset, "full")]
        if dataset in ["voc", "coco", "ade"] and z["area_fraction"][i] < .005:
            member_groups.append((dataset + "_canvas_lt0p5pct", "tiny"))
        if dataset == "coco" and "only_native_small" in extra and "contains_native_medium_or_large" in extra:
            small = bool(extra["only_native_small"][i])
            large = bool(extra["contains_native_medium_or_large"][i])
            if small == large:
                raise ValueError("COCO native partition must be disjoint and exhaustive")
            member_groups.append(("coco_native_only_small" if small else "coco_native_contains_larger", "tiny"))
        if dataset == "ade" and "effective_area_fraction" in extra:
            value = float(extra["effective_area_fraction"][i])
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError("effective_area_fraction must be in (0,1]")
            member_groups.append(("ade_valid_le5pct" if value <= .05 else "ade_valid_gt5pct", "valid"))
        for group, family in member_groups:
            groups.append(dict(group=group, **identity))
            group_families[group] = family
    specs = []
    expected = ["CLIP_Surgery", "Grad_ECLIP", "LeGrad_summed_grid", "LeGrad_raw_native"]
    if methods != expected:
        raise ValueError("primary family preset requires the four documented comparators in canonical order")
    for group, family in group_families.items():
        sizes = {"full": [12, 12, 12, 4], "tiny": [15, 15, 15, 5], "valid": [8] * 4}[family]
        for method, size in zip(methods, sizes):
            specs.append(dict(group=group, reference="PCLM", comparator=method,
                              metrics=[m for m in ["AP", "P_U", "IoU0"] if m in names], family_tests=size))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", records)
    write_csv(output / "groups.csv", groups)
    (output / "comparisons.json").write_text(json.dumps(specs, indent=2) + "\n")
    return len(records), len(groups), len(specs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--strata", help="Optional identity-aligned NPZ with native/valid-area stratum arrays")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        prepare(args.input, args.output, args.strata)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
