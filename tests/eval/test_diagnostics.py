"""Feature match, edit match and interface deviation on parts with known defects."""
from __future__ import annotations

from pathlib import Path

import pytest
from build123d import Box, Cylinder, Location, Part, Pos, export_step

from cadgenbench.audit.parts import PARTS
from cadgenbench.eval.edit_match import edit_match
from cadgenbench.eval.faces import FacedPart
from cadgenbench.eval.feature_match import feature_match
from cadgenbench.eval.interface_deviation import interface_deviation, iso_2768_class

PLATE = next(p for p in PARTS if p.name == "plate")


def _faced(tmp_path: Path, name: str, solid: Part) -> FacedPart:
    path = tmp_path / f"{name}.step"
    export_step(solid, str(path))
    return FacedPart(path)


@pytest.fixture
def plate(tmp_path: Path):
    return lambda name, **defects: _faced(tmp_path, name, PLATE.build(**defects))


def test_feature_match_sees_a_missing_pocket(plate) -> None:
    gt = plate("gt")
    assert feature_match(plate("same"), gt).score == 1.0
    got = feature_match(plate("no_pocket", pocket_depth=6), gt)
    assert len(got.missing) == 5 and not got.extra
    assert got.score == pytest.approx(13 / 18)
    assert {f.kind for f in got.missing} == {"plane"}


def test_feature_match_ignores_how_faces_are_split(tmp_path: Path) -> None:
    whole = _faced(tmp_path, "whole", Box(40, 20, 10))
    halves = Part(children=[]) + Pos(-10, 0, 0) * Box(20, 20, 10)
    halves = halves.fuse(Pos(10, 0, 0) * Box(20, 20, 10))
    split = _faced(tmp_path, "split", halves)
    assert len(split.faces) == len(whole.faces) == 6
    assert feature_match(split, whole).score == 1.0


@pytest.mark.parametrize("defects, size, position", [
    ({}, 0.0, 0.0), ({"bore": 1.0}, 1.0, 0.0), ({"bore": -0.5}, -0.5, 0.0),
])
def test_deviation_measures_the_bore(plate, tmp_path: Path, defects, size, position) -> None:
    region = _faced(tmp_path, "region", PLATE.regions()[-1][3])
    got = interface_deviation(region, plate("c", **defects), plate("gt"))
    assert got.found
    assert got.nominal == pytest.approx(30, abs=0.1)
    assert got.size_error == pytest.approx(size, abs=0.02)
    assert got.position_error == pytest.approx(position, abs=0.02)


def test_deviation_separates_position_from_size(plate, tmp_path: Path) -> None:
    region = _faced(tmp_path, "region", PLATE.regions()[0][3])
    got = interface_deviation(region, plate("c", shift=2.0), plate("gt"))
    assert got.size_error == pytest.approx(0, abs=0.02)
    assert got.position_error == pytest.approx(2.0, abs=0.02)


def test_deviation_reports_an_absent_hole(plate, tmp_path: Path) -> None:
    region = _faced(tmp_path, "region", PLATE.regions()[-1][3])
    filled = PLATE.build() + Pos(45, 0, 0) * Cylinder(15, 12)
    got = interface_deviation(region, _faced(tmp_path, "c", filled), plate("gt"))
    assert not got.found and got.to_dict()["iso_2768"] is None


@pytest.mark.parametrize("nominal, error, expected", [
    (30, 0.1, "f"), (30, 0.2, "m"), (30, -0.5, "c"), (30, 1.0, "v"), (30, 1.01, None),
    (2, 0.3, None), (5000, 0.0, None),
])
def test_iso_2768_class(nominal, error, expected) -> None:
    assert iso_2768_class(nominal, error) == expected


@pytest.mark.parametrize("defects, low, high", [
    ({}, 0, 0), ({"bore": 4}, 1, 1), ({"bore": 2}, 0, 0), ({"bore": -4}, 0, 0),
    ({"bore": 4, "shift": 1}, 0.5, 0.9), ({"shift": 1}, 0, 0),
])
def test_edit_match(plate, defects, low, high) -> None:
    got = edit_match(plate("c", **defects), plate("input"), plate("gt", bore=4))
    assert low <= got.score <= high


def test_edit_match_rejects_an_empty_edit(plate) -> None:
    with pytest.raises(ValueError, match="changes no face"):
        edit_match(plate("c"), plate("input"), plate("gt"))


def test_deviation_rejects_a_region_that_misses_the_ground_truth(plate, tmp_path: Path) -> None:
    region = _faced(tmp_path, "region", PLATE.regions()[-1][3])
    with pytest.raises(ValueError, match="touches no surface"):
        interface_deviation(region, plate("c"), plate("gt", bore=4))


def test_grader_scores_an_edit_from_the_fixture_input(tmp_path: Path, monkeypatch) -> None:
    """The input is aligned to the ground truth, so its own pose is irrelevant."""
    from cadgenbench.common.artifacts import StepArtifacts
    from cadgenbench.eval.evaluate import _edit_match_dict

    inputs = tmp_path / "data" / "inputs" / "e1"
    inputs.mkdir(parents=True)
    export_step(PLATE.build().moved(Location((5, 6, 7), (10, 20, 30))), str(inputs / "input.step"))
    gt = tmp_path / "gt.step"
    export_step(PLATE.build(bore=4), str(gt))
    monkeypatch.setenv("CADGENBENCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CADGENBENCH_DATA_REPO", raising=False)
    got = _edit_match_dict("e1", gt, gt, gt_artifacts=StepArtifacts(gt, is_ground_truth=True))
    assert got["score"] == 1.0 and got["n_changed"] == 2
