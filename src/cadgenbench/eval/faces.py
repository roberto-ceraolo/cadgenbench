"""Per-face surface access: which BREP faces of one part exist on another.

Shared by the feature, edit and interface-deviation metrics. Faces are taken
after merging same-domain neighbours, so a plane that one CAD kernel exports in
two halves counts once and the result does not depend on the feature tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

# Chord error of the face mesh, as a fraction of the part diagonal. Ten times
# finer than the scoring mesh: these metrics resolve offsets, not volumes.
FACE_DEFLECTION_FRACTION = 1e-4
_ANGULAR_DEFLECTION_RAD = 0.1


@dataclass(frozen=True)
class Face:
    """One merged BREP face with its own triangulation (outward winding)."""

    kind: str  # "plane", "cylinder", ... as named by OCC
    triangles: np.ndarray  # (T, 3, 3) corner coordinates

    @cached_property
    def _cross(self) -> np.ndarray:
        t = self.triangles
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    @property
    def area(self) -> float:
        return float(np.linalg.norm(self._cross, axis=1).sum() / 2)

    @property
    def centre(self) -> np.ndarray:
        weight = np.linalg.norm(self._cross, axis=1)
        return (self.triangles.mean(axis=1) * weight[:, None]).sum(axis=0) / weight.sum()

    def sample(self, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """*n* area-weighted points on the face with their unit facet normals."""
        rng = np.random.default_rng(seed)
        size = np.linalg.norm(self._cross, axis=1)
        pick = rng.choice(len(size), size=n, p=size / size.sum())
        u, v = rng.random((2, n))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        a, b, c = np.moveaxis(self.triangles[pick], 1, 0)
        points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
        return points, self._cross[pick] / size[pick, None]


class FacedPart:
    """A STEP part as a list of merged faces plus a closest-point query."""

    def __init__(self, step: str | Path, *, merge: bool = True) -> None:
        self.step = Path(step)
        self.faces, self.diagonal = _load_faces(self.step, merge=merge)

    @cached_property
    def _scene(self):  # type: ignore[no-untyped-def]
        import open3d as o3d

        corners = np.concatenate([f.triangles for f in self.faces]).reshape(-1, 3)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(corners.astype(np.float32)),
            o3d.core.Tensor(np.arange(len(corners), dtype=np.uint32).reshape(-1, 3)),
        )
        return scene

    def closest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest surface point and its unit facet normal, per query point."""
        import open3d as o3d

        hit = self._scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
        return (
            hit["points"].numpy().astype(np.float64),
            hit["primitive_normals"].numpy().astype(np.float64),
        )


def _load_faces(step: Path, *, merge: bool) -> tuple[list[Face], float]:
    from build123d import import_step
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    # Always a fresh load: meshing mutates the shape, and callers hold a
    # coarser triangulation of the same part.
    shape = import_step(str(step))
    diagonal = float(shape.bounding_box().diagonal)
    wrapped = shape.wrapped
    if merge:
        unify = ShapeUpgrade_UnifySameDomain(wrapped, True, True, False)
        unify.Build()
        wrapped = unify.Shape()
    BRepMesh_IncrementalMesh(
        wrapped, FACE_DEFLECTION_FRACTION * diagonal, False, _ANGULAR_DEFLECTION_RAD, True,
    )
    faces: list[Face] = []
    explorer = TopExp_Explorer(wrapped, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        explorer.Next()
        loc = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, loc)
        if mesh is None:
            raise RuntimeError(f"{step.name}: a face has no triangulation")
        trsf = loc.Transformation()
        nodes = np.array([
            (p.X(), p.Y(), p.Z())
            for p in (mesh.Node(i).Transformed(trsf) for i in range(1, mesh.NbNodes() + 1))
        ])
        index = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)]) - 1
        if face.Orientation() == TopAbs_REVERSED:
            index = index[:, ::-1]
        corners = nodes[index]
        size = np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1,
        )
        corners = corners[size > 0]
        if len(corners):
            kind = BRepAdaptor_Surface(face).GetType().name.removeprefix("GeomAbs_").lower()
            faces.append(Face(kind=kind, triangles=corners))
    if not faces:
        raise RuntimeError(f"{step.name}: no faces")
    return faces, diagonal
