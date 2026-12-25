"""Run the scorer on parts with known defects and flag insane rankings.

    python -m cadgenbench.audit [--poses 6] [--json out.json]

Properties checked, none of which needs a private dataset:

- **Pose invariance**: the defect-free part, submitted in any rigid pose,
  must score 1.
- **Monotonicity**: along a ladder of one growing defect, no axis that the
  defect touches (and hence the CAD Score) may go up.
- **Mesh invariance**: the defect-free part, meshed finer, must score 1.
- **Edits**: on an editing task, edit match must score the unchanged input 0,
  the exact edit 1, and an edit with collateral damage in between.

Exit code is 1 when a property is violated.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

from cadgenbench.audit.parts import PARTS, AuditPart

# Scores may wobble by sampling noise; rises below this are not violations.
NOISE = 0.01


def score_step(
    candidate: Path, gt_dir: Path, *, mesh_scale: float = 1.0,
) -> dict[str, float]:
    """CAD Score and its axes through the grader's own helpers, minus renders."""
    from cadgenbench.common.artifacts import StepArtifacts
    from cadgenbench.common.mesh import deflection_for_bbox
    from cadgenbench.eval import evaluate as ev
    from cadgenbench.eval.faces import FacedPart
    from cadgenbench.eval.feature_match import feature_match
    from cadgenbench.eval.shape_similarity import compare_step_files

    gt = gt_dir / ev.GT_STEP_NAME
    gt_art = StepArtifacts(gt, is_ground_truth=True)
    deflection = deflection_for_bbox(gt_art.analysis.measurements.bounding_box.diagonal)
    raw = StepArtifacts(candidate, deflection_override=deflection * mesh_scale)
    validation = ev._validation_dict(candidate, artifacts=raw)
    if not validation.get("is_valid"):
        return dict.fromkeys(("cad", "shape", "interface", "topology", "features"), 0.0)
    with tempfile.TemporaryDirectory() as tmp:
        aligned = Path(tmp) / "aligned" / "output_aligned.step"
        ev._align_or_reuse(
            candidate, aligned, Path(tmp) / "renders",
            raw_artifacts=raw, gt_artifacts=gt_art, data={}, force=True,
        )
        art = StepArtifacts(aligned)
        shape = compare_step_files(
            aligned, gt, align=False, candidate_artifacts=art, gt_artifacts=gt_art,
        ).scores
        interface = ev._interface_metrics_dict(
            aligned, gt_dir, gt, candidate_artifacts=art, gt_artifacts=gt_art,
        )
        features = feature_match(FacedPart(aligned), FacedPart(gt)).score
    topology = ev._topology_metrics_dict(
        candidate, gt, validation, candidate_artifacts=raw, gt_artifacts=gt_art,
    )
    cad = ev._cad_score(
        scores=shape, interface_metrics=interface, topology_metrics=topology,
        validation=validation, weights=ev.GENERATION_AXIS_WEIGHTS,
    )
    return {
        "cad": cad,
        "shape": shape["shape_similarity_score"],
        "interface": interface["score"],
        "topology": topology["score"],
        "features": features,
    }


def _random_poses(n: int, seed: int = 0) -> list[tuple[tuple, tuple]]:
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    rots = Rotation.random(n, random_state=np.random.RandomState(seed))
    return [
        (tuple(rng.uniform(-50, 50, 3)), tuple(r.as_euler("XYZ", degrees=True)))
        for r in rots
    ]


def audit_part(part: AuditPart, workdir: Path, n_poses: int) -> list[dict]:
    from build123d import Location, export_step

    gt_dir = part.write_fixture(workdir / part.name)
    rows: list[dict] = []

    def add(kind, group, label, solid, **options):
        cand = workdir / "candidate.step"
        export_step(solid, str(cand))
        row = {"part": part.name, "kind": kind, "group": group, "label": label,
               **score_step(cand, gt_dir, **options)}
        rows.append(row)
        print("{part:8s} {group:26s} {label:10s} cad={cad:.3f} shape={shape:.3f} "
              "interface={interface:.3f} topology={topology:.3f} features={features:.3f}".format(**row), flush=True)

    add("pose", "defect-free, GT pose", "-", part.build())
    for i, (t, r) in enumerate(_random_poses(n_poses), 1):
        add("pose", "defect-free, random pose", f"#{i}", part.build().moved(Location(t, r)))
    for scale in (0.5, 0.2):
        add("pose", "defect-free, finer mesh", f"x{scale}", part.build(), mesh_scale=scale)
    for group, steps in part.ladders.items():
        for label, defects in steps:
            add("ladder", group, label, part.build(**defects))
    return rows


def audit_edit(workdir: Path) -> list[dict]:
    """Editing task on the plate: open the bore from 30 to 34 mm."""
    from build123d import export_step

    from cadgenbench.eval.edit_match import edit_match
    from cadgenbench.eval.faces import FacedPart

    build = next(p for p in PARTS if p.name == "plate").build

    def part(name: str, **defects) -> FacedPart:
        path = workdir / f"edit_{name}.step"
        export_step(build(**defects), str(path))
        return FacedPart(path)

    original, target = part("input"), part("target", bore=4)
    rows = []
    for label, expected, defects in (
        ("input unchanged", "zero", {}),
        ("exact edit", "one", {"bore": 4}),
        ("half the change", "zero", {"bore": 2}),
        ("wrong direction", "zero", {"bore": -4}),
        ("exact edit, bolts moved", "between", {"bore": 4, "shift": 1}),
        ("exact edit, pocket lost", "between", {"bore": 4, "pocket_depth": 6}),
    ):
        score = edit_match(part("candidate", **defects), original, target).score
        rows.append({"part": "plate", "kind": "edit", "group": "bore 30 to 34",
                     "label": label, "expected": expected, "edit": score})
        print(f"plate    edit: {label:28s} edit_match={score:.3f}", flush=True)
    return rows


def violations(rows: list[dict]) -> list[str]:
    out = []
    for r in rows:
        if r["kind"] == "pose" and r["cad"] < 1 - NOISE:
            out.append(f"pose: {r['part']} {r['group']} {r['label']} scores {r['cad']:.3f}, expected 1")
        if r["kind"] == "edit":
            sane = {"zero": r["edit"] == 0, "one": r["edit"] == 1, "between": 0 < r["edit"] < 1}
            if not sane[r["expected"]]:
                out.append(f"edit: {r['label']} scores {r['edit']:.3f}, expected {r['expected']}")
    ladders: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["kind"] == "ladder":
            ladders.setdefault((r["part"], r["group"]), []).append(r)
    for (part, group), steps in ladders.items():
        for axis in ("cad", "interface", "features"):
            for a, b in zip(steps, steps[1:]):
                if b[axis] > a[axis] + NOISE:
                    out.append(f"order: {part} {group}, {axis}: {a['label']} = {a[axis]:.3f} "
                               f"but {b['label']} = {b[axis]:.3f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", type=int, default=6, help="random poses per part")
    ap.add_argument("--part", action="append", help="limit to this part (repeatable)")
    ap.add_argument("--json", type=Path, help="also write the raw rows here")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for part in PARTS:
            if not args.part or part.name in args.part:
                rows += audit_part(part, Path(tmp), args.poses)
        rows += audit_edit(Path(tmp))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    bad = violations(rows)
    print(f"\n{len(bad)} violation(s) in {len(rows)} cases")
    for line in bad:
        print(" -", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
