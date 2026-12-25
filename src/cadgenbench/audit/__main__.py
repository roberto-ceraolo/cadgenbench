"""Run the scorer on parts with known defects and flag insane rankings.

    python -m cadgenbench.audit [--poses 6] [--json out.json]

Two properties are checked, neither of which needs a private dataset:

- **Pose invariance**: the defect-free part, submitted in any rigid pose,
  must score 1.
- **Monotonicity**: along a ladder of one growing defect, no axis that the
  defect touches (and hence the CAD Score) may go up.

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


def score_step(candidate: Path, gt_dir: Path) -> dict[str, float]:
    """CAD Score and its axes through the grader's own helpers, minus renders."""
    from cadgenbench.common.artifacts import StepArtifacts
    from cadgenbench.common.mesh import deflection_for_bbox
    from cadgenbench.eval import evaluate as ev
    from cadgenbench.eval.shape_similarity import compare_step_files

    gt = gt_dir / ev.GT_STEP_NAME
    gt_art = StepArtifacts(gt, is_ground_truth=True)
    deflection = deflection_for_bbox(gt_art.analysis.measurements.bounding_box.diagonal)
    raw = StepArtifacts(candidate, deflection_override=deflection)
    validation = ev._validation_dict(candidate, artifacts=raw)
    if not validation.get("is_valid"):
        return {"cad": 0.0, "shape": 0.0, "interface": 0.0, "topology": 0.0}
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

    def add(kind, group, label, solid):
        cand = workdir / "candidate.step"
        export_step(solid, str(cand))
        row = {"part": part.name, "kind": kind, "group": group, "label": label,
               **score_step(cand, gt_dir)}
        rows.append(row)
        print("{part:8s} {group:26s} {label:10s} cad={cad:.3f} shape={shape:.3f} "
              "interface={interface:.3f} topology={topology:.3f}".format(**row), flush=True)

    add("pose", "defect-free, GT pose", "-", part.build())
    for i, (t, r) in enumerate(_random_poses(n_poses), 1):
        add("pose", "defect-free, random pose", f"#{i}", part.build().moved(Location(t, r)))
    for group, steps in part.ladders.items():
        for label, defects in steps:
            add("ladder", group, label, part.build(**defects))
    return rows


def violations(rows: list[dict]) -> list[str]:
    out = []
    for r in rows:
        if r["kind"] == "pose" and r["cad"] < 1 - NOISE:
            out.append(f"pose: {r['part']} {r['group']} {r['label']} scores {r['cad']:.3f}, expected 1")
    ladders: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["kind"] == "ladder":
            ladders.setdefault((r["part"], r["group"]), []).append(r)
    for (part, group), steps in ladders.items():
        for axis in ("cad", "interface"):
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
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    bad = violations(rows)
    print(f"\n{len(bad)} violation(s) in {len(rows)} cases")
    for line in bad:
        print(" -", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
