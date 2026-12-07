"""Query-weighted means and parent-image clustered paired intervals.

The resampling algorithm matches the study protocol: average fixed support banks
within each query, sample parents with replacement, retain every included class
query of each sampled parent, and divide by the sampled number of queries.
"""
import numpy as np


def bank_summary(values):
    """Return mean (%) and sample SD (pp) for [query, bank] fractions.

    A single column denotes one fixed run and has no support-bank SD. Do not
    manufacture zero SDs by replicating deterministic methods over bank labels.
    """
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError("values must be a nonempty finite [query, bank] matrix")
    if np.any((a < 0) | (a > 1)):
        raise ValueError("metric values must be fractions in [0, 1]")
    bank_means = a.mean(axis=0) * 100
    return float(a.mean() * 100), (
        float(bank_means.std(ddof=1)) if a.shape[1] > 1 else None
    )


def clustered_draws(differences, parent_ids, *, draws=10000, seed=20261204,
                    chunk_size=128):
    """Return [draw, contrast] differences in percentage points.

    `parent_ids` must identify the parent uniquely, including its dataset when
    datasets are combined. Each row of `differences` corresponds to one query.
    The RNG is restarted for each cohort, as in the paper's primary analysis.
    """
    d = np.asarray(differences, dtype=np.float64)
    ids = np.asarray(parent_ids, dtype=str)
    if d.ndim != 2 or not len(d) or ids.shape != (len(d),):
        raise ValueError("need finite [query, contrast] differences and one parent per query")
    if not d.shape[1] or not np.isfinite(d).all():
        raise ValueError("differences must be finite with at least one contrast")
    if draws < 2 or chunk_size < 1:
        raise ValueError("draws must be >=2 and chunk_size must be positive")
    unique, inverse = np.unique(ids, return_inverse=True)
    n = len(unique)
    sums = np.zeros((n, d.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, d)
    counts = np.bincount(inverse, minlength=n)
    rng = np.random.default_rng(seed)
    parts = []
    for start in range(0, draws, chunk_size):
        size = min(chunk_size, draws - start)
        sampled = rng.integers(0, n, (size, n))
        # Count-matrix form preserves the numerical order of the research code.
        weights = np.bincount(
            (sampled + np.arange(size)[:, None] * n).ravel(),
            minlength=size * n,
        ).reshape(size, n)
        parts.append((weights @ sums) / (weights @ counts)[:, None])
    return np.concatenate(parts, axis=0) * 100


def paired_intervals(differences, parent_ids, family_tests, *, draws=10000,
                     seed=20261204):
    """Nominal/Bonferroni percentile CIs for explicitly declared contrast families.

    `family_tests` counts ALL tests in the prespecified family, including tests
    on other cohorts. It is not inferred from the number of rows displayed.
    """
    d = np.asarray(differences, dtype=np.float64)
    sizes = np.asarray(family_tests)
    if d.ndim != 2 or sizes.shape != (d.shape[1],):
        raise ValueError("one family size is required for each contrast")
    if not np.isfinite(sizes.astype(float)).all() or np.any(sizes < 1) or np.any(sizes != sizes.astype(int)):
        raise ValueError("family sizes must be positive integers")
    distribution = clustered_draws(d, parent_ids, draws=draws, seed=seed)
    records = []
    for j, family in enumerate(sizes.astype(int)):
        lo, hi, alo, ahi = np.quantile(
            distribution[:, j], [.025, .975, .025 / family, 1 - .025 / family]
        )
        records.append(dict(
            delta_pp=float(d[:, j].mean() * 100), CI95_lo_pp=float(lo),
            CI95_hi_pp=float(hi), family_tests=int(family),
            adjusted_coverage_percent=float(100 * (1 - .05 / family)),
            adjusted_CI_lo_pp=float(alo), adjusted_CI_hi_pp=float(ahi),
        ))
    return records
