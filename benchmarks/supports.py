"""Deterministic bank sampling and validation of nested ordered K prefixes."""
import argparse
import json
from pathlib import Path
import numpy as np
from .aggregate import read_csv, write_csv


def sample(candidates, excluded_before=(), excluded_after=(), seeds=(11, 23, 37, 53, 71),
           k_values=(1, 2, 5, 10, 20)):
    """One NumPy RNG stream per bank; lexicographic classes and parent IDs.

    Candidates contain class-present native parents before exclusions. `eligible`
    is 0/1 for known foreground AND known background after the declared mask
    preprocessing, checked by the producer (224-nearest for the K=20 extension).
    The 60-parent development exclusion is before permutation; the fixed-query
    parent and mask-eligibility exclusions are after permutation.
    The same full permutation is filtered for all K, preserving nested prefixes.
    """
    ks = sorted(set(k_values))
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("K values must be positive integers")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("bank seeds must be nonempty and unique")
    before, after = set(excluded_before), set(excluded_after)
    by_class, seen = {}, set()
    for record in candidates:
        name, parent = record.get("class_name"), record.get("image_id")
        if not name or not parent or str(record.get("eligible")) not in ["0", "1"]:
            raise ValueError("candidates need class_name, image_id, eligible=0/1")
        if (name, parent) in seen:
            raise ValueError("duplicate class-parent candidate")
        seen.add((name, parent))
        by_class.setdefault(name, [])
        if parent not in before:
            by_class[name].append(record)
    if not by_class:
        raise ValueError("candidate list cannot be empty")
    banks = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for name in sorted(by_class):
            ordered = sorted(by_class[name], key=lambda r: r["image_id"])
            shuffled = [ordered[i] for i in rng.permutation(len(ordered))]
            eligible = [r for r in shuffled if r["image_id"] not in after and str(r["eligible"]) == "1"]
            if len(eligible) < max(ks):
                raise ValueError(f"insufficient eligible parents for {name}: {len(eligible)} < K={max(ks)}")
            for k in ks:
                for rank, record in enumerate(eligible[:k], 1):
                    banks.append(dict(bank=str(seed), class_name=name, K=k,
                                      rank=rank, image_id=record["image_id"]))
    validate_prefixes(banks)
    return banks


def validate_prefixes(rows):
    groups = {}
    for row in rows:
        try:
            k, rank = int(row["K"]), int(row["rank"])
            group = (str(row["bank"]), row["class_name"])
            parent = row["image_id"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("prefix rows require bank,class_name,K,rank,image_id") from exc
        if k < 1 or rank < 1 or rank > k or not parent:
            raise ValueError("invalid K, rank or image_id")
        members = groups.setdefault(group, {}).setdefault(k, {})
        if rank in members:
            raise ValueError("duplicate rank in bank/class/K")
        members[rank] = parent
    if not groups:
        raise ValueError("no ordered support rows supplied")
    for key, counts in groups.items():
        for k, selected in counts.items():
            if set(selected) != set(range(1, k + 1)) or len(set(selected.values())) != k:
                raise ValueError(f"incomplete or repeated parent prefix for {key}, K={k}")
        longest = counts[max(counts)]
        for k, selected in counts.items():
            if any(parent != longest[rank] for rank, parent in selected.items()):
                raise ValueError(f"K prefixes differ for {key}")
    return len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--candidates", required=True)
    s.add_argument("--exclusions", required=True, help="JSON with exclude_before and exclude_after lists")
    s.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    s.add_argument("--K", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    s.add_argument("--output", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--input", required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            print(json.dumps({"validated_bank_class_groups": validate_prefixes(read_csv(args.input))}))
        else:
            exclusions = json.loads(Path(args.exclusions).read_text())
            if not all(k in exclusions and isinstance(exclusions[k], list) for k in ["exclude_before", "exclude_after"]):
                raise ValueError("both exclusion lists must be explicit, even if empty")
            rows = sample(read_csv(args.candidates), exclusions["exclude_before"],
                          exclusions["exclude_after"], tuple(args.seeds), tuple(args.K))
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            write_csv(args.output, rows)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
