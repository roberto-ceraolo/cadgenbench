"""Feature match: every face counts once, however small it is.

Shape similarity weighs by area and volume, so a missing pocket or boss barely
moves it, and interface match only sees regions someone authored. Here a face of
the reference part is *present* when almost all of it lies on the candidate. The
score is the share of reference faces present, diluted by surplus candidate
faces. A face built wrong is one error, not a missing face plus an extra one.

Reported next to the CAD Score (``result.json["feature_metrics"]``) and not
weighted into it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cadgenbench.eval.faces import Face, FacedPart

# A sample is on the other part within this fraction of the reference diagonal.
TOLERANCE_FRACTION = 1e-3
_NORMAL_COS = float(np.cos(np.radians(20.0)))
# Share of a face that must lie on the other part for the face to be present.
PRESENT_COVERAGE = 0.9
_SAMPLES_PER_FACE = 256


def face_coverage(face: Face, other: FacedPart, tolerance: float) -> float:
    """Share of *face* that lies on *other*, same place and same outward side."""
    points, normals = face.sample(_SAMPLES_PER_FACE)
    foot, foot_normal = other.closest(points)
    near = np.linalg.norm(points - foot, axis=1) <= tolerance
    return float((near & (np.einsum("ij,ij->i", normals, foot_normal) >= _NORMAL_COS)).mean())


def present(faces: list[Face], other: FacedPart, tolerance: float) -> np.ndarray:
    """Boolean per face: is it present on *other*?"""
    return np.array(
        [face_coverage(f, other, tolerance) >= PRESENT_COVERAGE for f in faces], dtype=bool,
    )


@dataclass(frozen=True)
class FeatureMatch:
    """Share of faces present, plus the faces that broke it."""

    n_reference: int
    missing: tuple[Face, ...]  # reference faces absent from the candidate
    extra: tuple[Face, ...]  # candidate faces absent from the reference

    @property
    def score(self) -> float:
        surplus = max(0, len(self.extra) - len(self.missing))
        return (self.n_reference - len(self.missing)) / (self.n_reference + surplus)

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "n_reference": self.n_reference,
            "missing": [describe(f) for f in self.missing],
            "extra": [describe(f) for f in self.extra],
        }


def describe(face: Face) -> dict:
    """Name a face well enough to find it: type, area (mm2), centre (mm)."""
    return {
        "kind": face.kind,
        "area": round(face.area, 2),
        "centre": [round(float(v), 2) for v in face.centre],
    }


def feature_match(candidate: FacedPart, reference: FacedPart) -> FeatureMatch:
    """Compare two aligned parts face by face."""
    tolerance = TOLERANCE_FRACTION * reference.diagonal
    found = present(reference.faces, candidate, tolerance)
    wanted = present(candidate.faces, reference, tolerance)
    return FeatureMatch(
        n_reference=len(reference.faces),
        missing=tuple(f for f, ok in zip(reference.faces, found) if not ok),
        extra=tuple(f for f, ok in zip(candidate.faces, wanted) if not ok),
    )
