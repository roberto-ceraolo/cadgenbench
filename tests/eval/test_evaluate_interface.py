"""Focused tests for evaluate.py interface-metrics integration helper."""
from __future__ import annotations

from pathlib import Path

import pytest
from build123d import export_step

from cadgenbench.audit.parts import PARTS
from cadgenbench.eval.evaluate import _interface_metrics_dict
from cadgenbench.eval.interface_match import interface_score

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "jig_metric"


def test_interface_metrics_empty_when_no_jig_files(tmp_path: Path) -> None:
    got = _interface_metrics_dict(
        aligned_candidate_step=tmp_path / "candidate.step",
        fixture_dir=tmp_path,
        gt_step=tmp_path / "ground_truth.step",
        n_samples=4,
    )
    assert got == {}


def test_interface_metrics_for_correct_candidate() -> None:
    fixture = FIXTURES_DIR / "test_3"
    got = _interface_metrics_dict(
        aligned_candidate_step=fixture / "candidates" / "correct.step",
        fixture_dir=fixture,
        gt_step=fixture / "gt.step",
        n_samples=4,
    )
    assert got["score"] == pytest.approx(1.0, abs=1e-3)
    assert set(got["contexts"]) == {"1"}
    assert got["contexts"]["1"]["score"] == pytest.approx(1.0, abs=1e-3)
    assert len(got["contexts"]["1"]["sub_volumes"]) == 5


def test_interface_metrics_missing_hole_scores_zero() -> None:
    fixture = FIXTURES_DIR / "test_2"
    got = _interface_metrics_dict(
        aligned_candidate_step=fixture / "candidates" / "broken_2_missing_hole.step",
        fixture_dir=fixture,
        gt_step=fixture / "gt.step",
        n_samples=4,
    )
    assert got["score"] == pytest.approx(0.0, abs=1e-6)
    assert got["contexts"]["1"]["score"] == pytest.approx(0.0, abs=1e-6)


def test_grader_applies_the_documented_ramp() -> None:
    """The grader's score must equal interface_score(), not the raw IoU."""
    fixture = FIXTURES_DIR / "test_1"
    candidate = fixture / "candidates" / "broken_1_small_hole.step"
    got = _interface_metrics_dict(
        aligned_candidate_step=candidate, fixture_dir=fixture, gt_step=fixture / "gt.step",
    )
    assert got["score"] == pytest.approx(interface_score(candidate, fixture), abs=1e-3)
    assert min(got["contexts"]["1"]["sub_volumes"].values()) > got["score"]


def test_features_of_one_group_share_a_pose(tmp_path: Path) -> None:
    """Holes that drift apart fit no single pose, so the group must fail."""
    part = next(p for p in PARTS if p.name == "plate")
    fixture = part.write_fixture(tmp_path / "gt")
    scores = []
    for spread in (0.0, 1.0, 2.0):
        candidate = tmp_path / f"spread_{spread}.step"
        export_step(part.build(spread=spread), str(candidate))
        scores.append(_interface_metrics_dict(
            aligned_candidate_step=candidate, fixture_dir=fixture,
            gt_step=fixture / "ground_truth.step", n_samples=256,
        )["contexts"]["1"]["score"])
    assert scores == [1.0, 0.0, 0.0]
