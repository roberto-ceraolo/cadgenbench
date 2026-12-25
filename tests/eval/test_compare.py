"""Statistics behind ``cadgenbench compare``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cadgenbench.cli import main
from cadgenbench.eval.compare import bootstrap_mean, compare_scores


def _run(root: Path, name: str, scores: dict[str, float]) -> Path:
    d = root / name
    d.mkdir()
    (d / "run_summary.json").write_text(json.dumps(
        {"per_sample_scores": {k: {"cad_score": v} for k, v in scores.items()}},
    ))
    return d


def test_pairing_resolves_a_gap_that_separate_intervals_hide() -> None:
    rng = np.random.default_rng(1)
    base = rng.uniform(0.1, 0.9, 81)
    a = {str(i): float(v) for i, v in enumerate(base)}
    b = {str(i): float(v + 0.02 + rng.normal(0, 0.02)) for i, v in enumerate(base)}
    ia, ib = (bootstrap_mean(np.array(list(x.values()))) for x in (a, b))
    assert ia.high > ib.low  # the two intervals overlap
    got = compare_scores(a, b)
    assert got.difference.low > 0 and got.p_value < 0.001


def test_identical_runs_are_not_different() -> None:
    scores = {"a": 0.5, "b": 0.7}
    got = compare_scores(scores, scores)
    assert got.p_value == 1.0 and got.wins == got.losses == 0


def test_different_samples_are_refused() -> None:
    with pytest.raises(ValueError, match="different samples"):
        compare_scores({"a": 1.0}, {"b": 1.0})


def test_cli(tmp_path: Path, capsys) -> None:
    a = _run(tmp_path, "a", {"1": 0.2, "2": 0.4})
    b = _run(tmp_path, "b", {"1": 0.3, "2": 0.5})
    assert main(["compare", str(a), str(b)]) == 0
    assert "difference: +0.1000" in capsys.readouterr().out
