"""Synthetic parts with authored interfaces, parameterised by defect size.

Each part exposes ``build(**defects)`` and the mating regions of the
*defect-free* part. All dimensions are mm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, radians, sin
from pathlib import Path
from typing import Callable

from build123d import (
    Box,
    Cylinder,
    Part,
    Plane,
    Pos,
    Rot,
    export_step,
)


@dataclass(frozen=True)
class AuditPart:
    name: str
    build: Callable[..., Part]
    # (context_id, index, "KOR" | "KIR", region solid)
    regions: Callable[[], list[tuple[int, int, str, Part]]]
    # ladder name -> [(severity label, defect kwargs), ...] in rising severity
    ladders: dict[str, list[tuple[str, dict]]] = field(default_factory=dict)

    def write_fixture(self, root: Path) -> Path:
        """Write ``ground_truth.step`` + jig sub-volumes, as the grader expects."""
        root.mkdir(parents=True, exist_ok=True)
        export_step(self.build(), str(root / "ground_truth.step"))
        for ctx, idx, fit, solid in self.regions():
            export_step(solid, str(root / f"jig_{ctx}__{idx}__{fit}.step"))
        return root


def _cyl(d: float, h: float, x: float, y: float, z: float = 0.0) -> Part:
    return Pos(x, y, z) * Cylinder(d / 2, h)


def _spread(points, e: float):
    """Move each point away from the pattern centroid by *e* along x and y."""
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    sgn = lambda v: (v > 1e-9) - (v < -1e-9)
    return [(x + sgn(x - cx) * e, y + sgn(y - cy) * e) for x, y in points]


# -- plate: bolt pattern + bore + blind pocket -------------------------------

_PLATE_BOLTS = [(-80, -40), (-80, 40), (-40, -40), (-40, 40)]


def _plate(shift=0.0, spread=0.0, bore=0.0, pocket_depth=0.0, thickness=0.0):
    bolts = [(x + shift, y) for x, y in _spread(_PLATE_BOLTS, spread)]
    p = Box(200, 120, 12 + thickness) - Pos(85, 45, 0) * Box(30, 30, 40)
    for x, y in bolts:
        p -= _cyl(9, 40, x, y)
    p -= _cyl(30 + bore, 40, 45, 0)
    depth = 6 - pocket_depth
    if depth > 0:
        p -= Pos(0, 30, 6 + thickness / 2 - depth / 2) * Box(20, 20, depth)
    return p


def _plate_regions():
    out = [(1, i, "KOR", _cyl(9, 12, x, y)) for i, (x, y) in enumerate(_PLATE_BOLTS, 1)]
    return [*out, (2, 1, "KOR", _cyl(30, 12, 45, 0))]


# -- bracket: chiral L with floor holes and a wall boss ----------------------

_BRACKET_BOLTS = [(25, -30), (25, 18), (65, -30), (65, 18)]


def _bracket(shift=0.0, spread=0.0, boss=0.0, mirror=False):
    p = Pos(40, 0, 5) * Box(80, 90, 10) + Pos(5, 0, 40) * Box(10, 90, 80)
    p += Pos(20, 35, 20) * Box(30, 8, 30)  # off-centre rib: makes the part chiral
    for x, y in _spread(_BRACKET_BOLTS, spread):
        p -= _cyl(8, 60, x + shift, y, 5)
    p += Pos(-6, -15 + boss, 55) * Rot(0, 90, 0) * Cylinder(8, 12)
    return p.mirror(Plane.XZ) if mirror else p


def _bracket_regions():
    out = [(1, i, "KOR", _cyl(8, 10, x, y, 5)) for i, (x, y) in enumerate(_BRACKET_BOLTS, 1)]
    return [*out, (2, 1, "KIR", Pos(-6, -15, 55) * Rot(0, 90, 0) * Cylinder(8, 12))]


# -- flange: nearly axisymmetric, clocked only by one dowel hole -------------


def _flange_bolts():
    return [(45 * cos(radians(60 * k)), 45 * sin(radians(60 * k))) for k in range(6)]


def _flange(shift=0.0, bore=0.0, clock=0.0):
    p = Cylinder(60, 15) - _cyl(40 + bore, 40, 0, 0)
    for x, y in _flange_bolts():
        p -= _cyl(9, 40, x + shift, y)
    a = radians(30 + clock)
    return p - _cyl(8, 40, 45 * cos(a), 45 * sin(a))


def _flange_regions():
    out = [(1, i, "KOR", _cyl(9, 15, x, y)) for i, (x, y) in enumerate(_flange_bolts(), 1)]
    a = radians(30)
    return [
        *out,
        (1, 7, "KOR", _cyl(8, 15, 45 * cos(a), 45 * sin(a))),
        (2, 1, "KOR", _cyl(40, 15, 0, 0)),
    ]


def _ladder(key: str, values, unit="mm"):
    return [(f"{v:g} {unit}", {key: v}) for v in values]


PARTS: tuple[AuditPart, ...] = (
    AuditPart("plate", _plate, _plate_regions, {
        "bolt pattern shifted": _ladder("shift", (0.25, 0.5, 1, 1.5, 2, 3, 4)),
        "bolt holes diverge": _ladder("spread", (0.25, 0.5, 1, 1.5, 2, 3)),
        "bore oversize": _ladder("bore", (0.25, 0.5, 1, 2, 4)),
        "blind pocket too shallow": _ladder("pocket_depth", (0.5, 1, 2, 4, 6)),
        "plate too thick": _ladder("thickness", (0.25, 0.5, 1, 2, 4)),
    }),
    AuditPart("bracket", _bracket, _bracket_regions, {
        "bolt pattern shifted": _ladder("shift", (0.25, 0.5, 1, 1.5, 2, 3)),
        "bolt holes diverge": _ladder("spread", (0.25, 0.5, 1, 1.5, 2, 3)),
        "boss shifted": _ladder("boss", (0.25, 0.5, 1, 1.5, 2, 3)),
        "mirrored part": [("left-hand", {"mirror": True})],
    }),
    AuditPart("flange", _flange, _flange_regions, {
        "bolt pattern shifted": _ladder("shift", (0.25, 0.5, 1, 1.5, 2, 3)),
        "bore oversize": _ladder("bore", (0.25, 0.5, 1, 2, 4)),
        "dowel clocked wrong": _ladder("clock", (0.5, 1, 2, 4, 8), "deg"),
    }),
)
