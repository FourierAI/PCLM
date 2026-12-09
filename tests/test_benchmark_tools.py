import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.aggregate import load_metrics, summarize
from benchmarks.statistics import bank_summary, clustered_draws, paired_intervals
from benchmarks.supports import sample, validate_prefixes
from benchmarks.prepare_primary import prepare


class BenchmarkToolsTests(unittest.TestCase):
    def test_cluster_resampling_matches_direct_parent_sampling(self):
        # Unequal class-query counts matter: parent A contributes two queries.
        d = np.array([[.8, .1], [.4, -.1], [-.2, .3]])
        parent = np.array(["A", "A", "B"])
        draws = clustered_draws(d, parent, draws=41, seed=19, chunk_size=7)
        rng = np.random.default_rng(19)
        expected = []
        for selection in rng.integers(0, 2, (41, 2)):
            indices = np.concatenate([np.flatnonzero(parent == ["A", "B"][i]) for i in selection])
            expected.append(d[indices].mean(axis=0) * 100)
        np.testing.assert_allclose(draws, expected, rtol=0, atol=2e-14)

    def test_bank_sd_is_sd_of_fixed_bank_means(self):
        values = np.array([[.1, .3], [.4, .8]])
        mean, sd = bank_summary(values)
        self.assertAlmostEqual(mean, 40)
        self.assertAlmostEqual(sd, np.std([25, 55], ddof=1))
        self.assertIsNone(bank_summary(values[:, :1])[1])

    def test_bonferroni_uses_declared_family_not_displayed_rows(self):
        d = np.arange(8, dtype=float)[:, None] / 100
        narrow = paired_intervals(d, list("abcdefgh"), [1], draws=301, seed=5)[0]
        wide = paired_intervals(d, list("abcdefgh"), [12], draws=301, seed=5)[0]
        self.assertLessEqual(wide["adjusted_CI_lo_pp"], narrow["CI95_lo_pp"])
        self.assertGreaterEqual(wide["adjusted_CI_hi_pp"], narrow["CI95_hi_pp"])
        with self.assertRaises(ValueError):
            paired_intervals(d, list("abcdefgh"), [1.5])

    def test_prefixes_preserve_stream_and_filter_after_permutation(self):
        candidates = [dict(class_name=c, image_id=f"p{i:02}", eligible=str(int(i != 3)))
                      for c in ["bird", "boat"] for i in range(20)]
        rows = sample(candidates, ["p00"], ["p02"], seeds=(11,), k_values=(1, 2, 5))
        self.assertEqual(validate_prefixes(rows), 2)
        self.assertFalse(any(r["image_id"] in ["p00", "p02", "p03"] for r in rows))
        reordered = sample(list(reversed(candidates)), ["p00"], ["p02"], seeds=(11,), k_values=(1, 2, 5))
        self.assertEqual(rows, reordered)
        corrupted = [dict(r) for r in rows]
        corrupted[0]["image_id"] = "different"
        with self.assertRaisesRegex(ValueError, "prefixes differ"):
            validate_prefixes(corrupted)

    @staticmethod
    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_csv_pipeline_pairs_query_banks_and_keeps_deterministic_sd_blank(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            rows, groups = [], []
            for i, parent in enumerate(["A", "A", "B"]):
                identity = dict(dataset="test", image_id=parent, class_name=f"c{i}")
                groups.append(dict(group="test", **identity))
                for bank, value in [(11, .2 + .1*i), (23, .4 + .1*i)]:
                    rows.append(dict(**identity, method="PCLM", bank=bank, AP=value))
                rows.append(dict(**identity, method="baseline", bank="", AP=.1 + .1*i))
            self.write_csv(p / "metrics.csv", rows)
            self.write_csv(p / "groups.csv", groups)
            specs = [dict(group="test", reference="PCLM", comparator="baseline", metrics=["AP"], family_tests=12)]
            (p / "comparisons.json").write_text(json.dumps(specs))
            summary, intervals = summarize(p / "metrics.csv", p / "groups.csv", p / "comparisons.json", p / "out", draws=101)
            self.assertAlmostEqual(summary[0]["mean_percent"], 40)
            self.assertIsNone(summary[1]["bank_sd_pp"])
            self.assertAlmostEqual(intervals[0]["delta_pp"], 20)
            self.assertEqual(intervals[0]["parents"], 2)
            self.assertTrue((p / "out" / "summary.tex").exists())
            # A missing baseline query must fail, not silently intersect cohorts.
            self.write_csv(p / "metrics.csv", rows[:-1])
            with self.assertRaisesRegex(ValueError, "lacks 1 selected queries"):
                summarize(p / "metrics.csv", p / "groups.csv", p / "comparisons.json", p / "out", draws=101)

    def test_empty_comparisons_replace_previous_interval_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            rows, groups = [], []
            for i in range(2):
                identity = dict(dataset="test", image_id=f"q{i}", class_name="bird")
                groups.append(dict(group="test", **identity))
                rows.append(dict(**identity, method="PCLM", bank="11", AP=.7 - .1*i))
                rows.append(dict(**identity, method="baseline", bank="", AP=.2 + .1*i))
            self.write_csv(p / "metrics.csv", rows)
            self.write_csv(p / "groups.csv", groups)
            comparisons = p / "comparisons.json"
            comparisons.write_text(json.dumps([dict(group="test", reference="PCLM",
                comparator="baseline", metrics=["AP"], family_tests=1)]))
            summarize(p / "metrics.csv", p / "groups.csv", comparisons, p / "out", draws=20)
            with (p / "out/paired_ci.csv").open(newline="") as stream:
                previous = csv.DictReader(stream)
                expected_header = previous.fieldnames
                self.assertEqual(len(list(previous)), 1)
            comparisons.write_text("[]")
            # Exercise both stale-output replacement and an initially empty run.
            for output in (p / "out", p / "fresh"):
                summary, intervals = summarize(p / "metrics.csv", p / "groups.csv",
                    comparisons, output, draws=20)
                self.assertTrue(summary)
                self.assertEqual(intervals, [])
                with (output / "paired_ci.csv").open(newline="") as stream:
                    current = csv.DictReader(stream)
                    self.assertEqual(current.fieldnames, expected_header)
                    self.assertEqual(list(current), [])
                self.assertEqual(json.loads((output / "receipt.json").read_text())["paired_rows"], 0)
                self.assertNotIn("baseline", (output / "paired_ci.tex").read_text())

    def test_metric_loader_rejects_missing_banks_duplicates_and_percentage_units(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.csv"
            base = dict(dataset="x", image_id="a", class_name="c", method="PCLM", bank="11", AP=.5)
            for rows in [[base, base], [base, dict(base, image_id="b", bank="23")], [dict(base, AP=70)]]:
                self.write_csv(p, rows)
                with self.assertRaises(ValueError):
                    load_metrics(p)

    def test_primary_adapter_validates_identity_and_emits_family_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            data = dict(dataset=np.array(["voc", "coco", "ade", "pets"]),
                image_id=np.array(["v", "c", "a", "p"]), class_name=np.array(["bird"]*4),
                area_fraction=np.array([.004, .003, .002, .02]), PCLM=np.full((4, 2, 3), .7),
                external=np.full((4, 4, 3), .5), seeds=np.array([11, 23]),
                metrics=np.array(["AP", "P_U", "IoU0"]),
                methods=np.array(["CLIP_Surgery", "Grad_ECLIP", "LeGrad_summed_grid", "LeGrad_raw_native"]))
            np.savez(p / "input.npz", **data)
            prepare(p / "input.npz", p / "out")
            specs = json.loads((p / "out" / "comparisons.json").read_text())
            family = {(s["group"], s["comparator"]):s["family_tests"] for s in specs}
            self.assertEqual(family["voc", "CLIP_Surgery"], 12)
            self.assertEqual(family["voc_canvas_lt0p5pct", "LeGrad_raw_native"], 5)
            np.savez(p / "strata.npz", dataset=data["dataset"], image_id=data["image_id"][::-1], class_name=data["class_name"])
            with self.assertRaisesRegex(ValueError, "identity and order"):
                prepare(p / "input.npz", p / "out", p / "strata.npz")
            data["external"][0, 0, 0] = np.nan
            np.savez(p / "input.npz", **data)
            with self.assertRaisesRegex(ValueError, "finite fractions"):
                prepare(p / "input.npz", p / "out")


if __name__ == "__main__":
    unittest.main()
