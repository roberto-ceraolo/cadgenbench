"""Is one run really better than another, or is it the draw of samples?

``cadgenbench compare A [B]`` reads the per-sample scores that ``evaluate``
already wrote. One run gets a confidence interval on its aggregate. Two runs are
compared sample by sample, which cancels how hard each sample is and resolves
much smaller gaps than their separate intervals suggest.

This covers uncertainty from the choice of samples. Run-to-run variance of a
stochastic agent needs repeated runs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cadgenbench.eval.run_summary import RUN_SUMMARY_NAME

_RESAMPLES = 10_000


@dataclass(frozen=True)
class Interval:
    """A mean with its 95% bootstrap interval."""

    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class PairedComparison:
    """Difference ``B - A`` over the shared samples."""

    difference: Interval
    p_value: float  # two-sided sign-flip permutation test
    wins: int  # samples where B scores higher
    losses: int
    n: int


def bootstrap_mean(values: np.ndarray, *, seed: int = 0) -> Interval:
    """95% percentile bootstrap interval of the mean."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("no scores to resample")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (_RESAMPLES, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Interval(float(values.mean()), float(low), float(high))


def compare_scores(
    a: dict[str, float], b: dict[str, float], *, seed: int = 0,
) -> PairedComparison:
    """Compare two runs over the same samples.

    Raises:
        ValueError: The runs do not cover the same samples.
    """
    if a.keys() != b.keys():
        raise ValueError(f"runs cover different samples: {sorted(a.keys() ^ b.keys())}")
    diff = np.array([b[k] - a[k] for k in sorted(a)])
    rng = np.random.default_rng(seed)
    flipped = np.abs((rng.choice((-1.0, 1.0), (_RESAMPLES, len(diff))) * diff).mean(axis=1))
    extreme = int((flipped >= abs(diff.mean()) - 1e-12).sum())
    return PairedComparison(
        difference=bootstrap_mean(diff, seed=seed),
        p_value=(extreme + 1) / (_RESAMPLES + 1),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        n=len(diff),
    )


def load_scores(run_dir: Path) -> dict[str, float]:
    """Per-sample CAD Scores from a run's ``run_summary.json``."""
    summary = json.loads((run_dir / RUN_SUMMARY_NAME).read_text())
    return {k: float(v["cad_score"]) for k, v in summary["per_sample_scores"].items()}


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``cadgenbench compare`` subcommand."""
    p = subparsers.add_parser(
        "compare", help="Confidence interval of a run, or a paired test of two.",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("run_a", type=Path, help="Evaluated results/<run_name>/ directory.")
    p.add_argument("run_b", type=Path, nargs="?", help="Second run, compared against the first.")
    p.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Execute ``cadgenbench compare``."""
    runs = [d for d in (args.run_a, args.run_b) if d is not None]
    scores = [load_scores(d) for d in runs]
    for run_dir, values in zip(runs, scores, strict=True):
        ci = bootstrap_mean(np.array(list(values.values())))
        print(f"{run_dir.name}: {ci.mean:.4f}  95% CI [{ci.low:.4f}, {ci.high:.4f}]  n={len(values)}")
    if len(runs) == 2:
        c = compare_scores(*scores)
        d = c.difference
        print(f"difference: {d.mean:+.4f}  95% CI [{d.low:+.4f}, {d.high:+.4f}]  "
              f"p={c.p_value:.4f}  better on {c.wins}, worse on {c.losses} of {c.n}")
    return 0
