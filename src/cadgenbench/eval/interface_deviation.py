"""Interface deviation: how far off a mating feature is, in millimetres.

The interface score is a volume IoU, so the same clearance error costs a small
hole much more than a large bore, and the number means nothing to a machinist.
This measures the mating surface itself and splits its error into a uniform
offset (wrong **size**) and a rigid shift (wrong **position**).

Reported next to the interface score and not weighted into it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cadgenbench.eval.faces import FacedPart

_SAMPLES_PER_FACE = 2000
# A region sample lies on the mating surface when the ground truth is this close.
_ON_SURFACE_FRACTION = 5e-4
# ...and straight along its normal. The cap that closes a region over a hole's
# mouth is near the rim only sideways, and must not be taken for a mating face.
_SIDEWAYS_FRACTION = 2e-5
_MIN_MATING_SHARE = 0.05
_MATE_COS = float(np.cos(np.radians(45.0)))
# Below this share of matched samples the feature is not there at all.
_FOUND_SHARE = 0.5
# A face counts whole towards the mating area above this share: samples next to
# its rim can match the neighbouring face instead.
_WHOLE_FACE_SHARE = 0.9
_FIT_ITERATIONS = 8

# ISO 2768-1 general tolerances for linear dimensions, +/- mm, by class. Rows
# are (nominal size up to and including, f, m, c, v); "v" has none below 3 mm.
ISO_2768_CLASSES = ("f", "m", "c", "v")
_ISO_2768_LINEAR = (
    (3.0, 0.05, 0.1, 0.2, None),
    (6.0, 0.05, 0.1, 0.3, 0.5),
    (30.0, 0.1, 0.2, 0.5, 1.0),
    (120.0, 0.15, 0.3, 0.8, 1.5),
    (400.0, 0.2, 0.5, 1.2, 2.5),
    (1000.0, 0.3, 0.8, 2.0, 4.0),
)


def iso_2768_class(nominal_mm: float, error_mm: float) -> str | None:
    """Tightest ISO 2768-1 class that admits *error_mm*, or ``None``."""
    for limit, *tolerances in _ISO_2768_LINEAR:
        if nominal_mm <= limit:
            for name, tolerance in zip(ISO_2768_CLASSES, tolerances, strict=True):
                if tolerance is not None and abs(error_mm) <= tolerance:
                    return name
            return None
    return None


@dataclass(frozen=True)
class Deviation:
    """Error of one mating feature. Lengths in mm; ``None`` when not found."""

    found: bool
    nominal: float  # effective width: the diameter, for a round feature
    size_error: float | None = None  # on the width; positive is larger
    position_error: float | None = None

    def to_dict(self) -> dict:
        rounded = lambda v: None if v is None else round(v, 3)  # noqa: E731
        return {
            "found": self.found,
            "nominal": rounded(self.nominal),
            "size_error": rounded(self.size_error),
            "position_error": rounded(self.position_error),
            "iso_2768": (
                iso_2768_class(self.nominal, self.size_error)
                if self.size_error is not None else None
            ),
        }


def interface_deviation(
    region: FacedPart, candidate: FacedPart, reference: FacedPart,
) -> Deviation:
    """Measure the feature described by *region* on an aligned *candidate*.

    Works for keep-out and keep-in regions alike: only the part of the region
    boundary that lies on the *reference* surface is measured.
    """
    points, normals, mating_area = _mating_surface(region, reference)
    volume = sum(
        float(np.einsum("ij,ij->", f.triangles[:, 0],
                        np.cross(f.triangles[:, 1], f.triangles[:, 2]))) / 6
        for f in region.faces
    )
    nominal = 4 * abs(volume) / mating_area  # equals D for a cylinder's wall
    shift, growth = np.zeros(3), 0.0
    # offset = growth + n . shift holds for small shifts only, so refit from the
    # shifted feature until it settles. Directions left free by it stay at 0.
    for _ in range(_FIT_ITERATIONS):
        moved = points + shift
        foot, foot_normal = candidate.closest(moved)
        matched = np.abs(np.einsum("ij,ij->i", normals, foot_normal)) >= _MATE_COS
        if matched.mean() < _FOUND_SHARE:
            return Deviation(found=False, nominal=nominal)
        n = normals[matched]
        offset = np.einsum("ij,ij->i", (foot - moved)[matched], n)
        growth, *step = np.linalg.lstsq(np.c_[np.ones(len(n)), n], offset, rcond=1e-3)[0]
        shift = shift + np.array(step)
        if np.linalg.norm(step) < 1e-4:
            break
    # Half the feature's own width off means it settled on something else.
    if max(abs(growth), np.linalg.norm(shift)) >= nominal / 2:
        return Deviation(found=False, nominal=nominal)
    return Deviation(
        found=True, nominal=nominal, size_error=float(2 * growth),
        position_error=float(np.linalg.norm(shift)),
    )


def _mating_surface(
    region: FacedPart, reference: FacedPart,
) -> tuple[np.ndarray, np.ndarray, float]:
    points, normals, area = [], [], 0.0
    limit = _ON_SURFACE_FRACTION * reference.diagonal
    for face in region.faces:
        p, n = face.sample(_SAMPLES_PER_FACE)
        foot, foot_normal = reference.closest(p)
        gap = foot - p
        along = np.einsum("ij,ij->i", gap, n)
        on = np.linalg.norm(gap, axis=1) <= limit
        on &= np.linalg.norm(gap - along[:, None] * n, axis=1) <= (
            _SIDEWAYS_FRACTION * reference.diagonal
        )
        on &= np.abs(np.einsum("ij,ij->i", n, foot_normal)) >= _MATE_COS
        share = float(on.mean())
        if share < _MIN_MATING_SHARE:
            continue
        points.append(p[on])
        normals.append(n[on])
        area += face.area * (1.0 if share >= _WHOLE_FACE_SHARE else share)
    if area <= 0:
        raise ValueError(f"{region.step.name} touches no surface of the ground truth")
    return np.concatenate(points), np.concatenate(normals), area
