"""Real B-Rep & Raycast DFM auditor for 3-Axis and 3+2 Axis Multi-Setup CNC Milling.

Performs true OpenCASCADE B-Rep & geometric verification (never fake passes):
1. Internal concave vertical corner radius R >= min_internal_corner_radius_mm (default 1.5 mm)
   - Detects unfilleted sharp concave internal vertical edges (R = 0.0 mm -> FAIL)
   - Inspects every concave vertical cylindrical fillet radius via BRepAdaptor_Surface
2. Multi-setup tool accessibility / undercut detection across declared ``machining_setups``
   (default 2-setup ``["+z", "-z"]`` for strict 3-axis; optional 3+2 side setups such as ``"-y"``)
3. Pocket / slot / channel depth-to-width aspect ratio via opposing-wall air-gap raycasting
4. Minimum aluminum wall / fin thickness via inward raycasting
5. Side-milling concave corner radius gate (``CNC-05``, active whenever horizontal side setups are declared):
   ensures zero sharp concave edges and R >= side_milling_min_corner_radius_mm (default 0.40 mm)
"""

from __future__ import annotations

import math
from typing import Any

import cadquery as cq
import numpy as np
import trimesh
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line
from OCP.gp import gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from ..geometry import shape_to_trimesh
from .common import DfmCheck, build_dfm_report
from .print3d_dfm import _measure_min_wall_thickness

_SETUP_VECTORS: dict[str, np.ndarray] = {
    "+z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "+x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-x": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}


def _normalize_machining_setups(raw_setups: Any) -> list[str]:
    if not raw_setups:
        return ["+z", "-z"]
    seen: list[str] = []
    for item in raw_setups:
        s = str(item).strip().lower()
        if s not in _SETUP_VECTORS:
            raise ValueError(f"Unsupported CNC machining setup {item!r}; expected one of {tuple(_SETUP_VECTORS)}")
        if s not in seen:
            seen.append(s)
    return seen or ["+z", "-z"]


def _face_outward_normal_at_point(face, pnt: gp_Pnt) -> np.ndarray | None:
    """Evaluate outward unit normal of a TopoDS_Face near pnt using UV projection."""
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf

    surf = BRepAdaptor_Surface(face, True)
    hsurf = surf.Surface().Surface()
    proj = GeomAPI_ProjectPointOnSurf(pnt, hsurf)
    if proj.NbPoints() < 1:
        return None
    u, v = proj.LowerDistanceParameters()
    p = gp_Pnt()
    d1u = gp_Vec()
    d1v = gp_Vec()
    surf.D1(u, v, p, d1u, d1v)
    n = d1u.Crossed(d1v)
    mag = n.Magnitude()
    if mag < 1e-9:
        return None
    n.Normalize()
    if face.Orientation() == TopAbs_REVERSED:
        n.Reverse()
    return np.array([n.X(), n.Y(), n.Z()], dtype=np.float64)


def _inspect_internal_vertical_corners(shape: cq.Shape, min_radius_mm: float) -> dict[str, Any]:
    """Check ALL vertical edges and vertical cylindrical faces for concave corner radii."""
    solid = shape.wrapped
    classifier = BRepClass3d_SolidClassifier(solid)

    # 1. Inspect vertical straight edges shared by two faces -> detect sharp concave corners (R=0)
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(solid, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    sharp_concave_edges: list[dict[str, Any]] = []
    for i in range(1, edge_face_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_face_map.FindKey(i))
        adaptor = BRepAdaptor_Curve(edge)
        if adaptor.GetType() != GeomAbs_Line:
            continue
        u0, u1 = adaptor.FirstParameter(), adaptor.LastParameter()
        if abs(u1 - u0) < 0.25:  # ignore tiny micro-seam edges < 0.25 mm
            continue
        p0, p1 = adaptor.Value(u0), adaptor.Value(u1)
        vec = np.array([p1.X() - p0.X(), p1.Y() - p0.Y(), p1.Z() - p0.Z()], dtype=np.float64)
        length = float(np.linalg.norm(vec))
        if length < 0.25:
            continue
        dir_v = vec / length
        if abs(dir_v[2]) < 0.98:  # only vertical edges (3-axis Z-axis corners)
            continue

        faces_list = edge_face_map.FindFromIndex(i)
        if faces_list.Extent() != 2:
            continue
        f1 = TopoDS.Face_s(faces_list.First())
        f2 = TopoDS.Face_s(faces_list.Last())

        p_mid = adaptor.Value(0.5 * (u0 + u1))
        n1 = _face_outward_normal_at_point(f1, p_mid)
        n2 = _face_outward_normal_at_point(f2, p_mid)
        if n1 is None or n2 is None:
            continue

        # Coplanar or tangent junction (e.g. plane meeting tangent fillet cylinder) -> smooth, not sharp!
        dot_n = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
        if dot_n > 0.96:
            continue

        # Orientation-invariant concavity test:
        # At a CONCAVE corner, both (n1 - n2) and (-n1 + n2) step INSIDE the solid!
        # At a CONVEX corner, both step OUTSIDE into empty air.
        eps = 0.08
        d_a = n1 - n2
        d_b = -n1 + n2
        na = float(np.linalg.norm(d_a))
        nb = float(np.linalg.norm(d_b))
        if na < 1e-6 or nb < 1e-6:
            continue
        d_a /= na
        d_b /= nb

        pa = gp_Pnt(p_mid.X() + eps * d_a[0], p_mid.Y() + eps * d_a[1], p_mid.Z() + eps * d_a[2])
        pb = gp_Pnt(p_mid.X() + eps * d_b[0], p_mid.Y() + eps * d_b[1], p_mid.Z() + eps * d_b[2])
        classifier.Perform(pa, 1e-5)
        st_a = classifier.State()
        classifier.Perform(pb, 1e-5)
        st_b = classifier.State()

        if st_a == TopAbs_IN and st_b == TopAbs_IN:
            sharp_concave_edges.append(
                {
                    "at_mm": [round(p_mid.X(), 3), round(p_mid.Y(), 3), round(p_mid.Z(), 3)],
                    "length_mm": round(length, 3),
                    "radius_mm": 0.0,
                }
            )

    # 2. Inspect vertical cylindrical faces -> measure concave internal corner fillet radii
    concave_fillets: list[dict[str, Any]] = []
    drilled_holes: list[dict[str, Any]] = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax_dir = cyl.Axis().Direction()
            if abs(ax_dir.Z()) > 0.98:
                u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
                if abs(v1 - v0) > 0.2:
                    u_mid = 0.5 * (u0 + u1)
                    v_mid = 0.5 * (v0 + v1)
                    p_mid = gp_Pnt()
                    d1u = gp_Vec()
                    d1v = gp_Vec()
                    surf.D1(u_mid, v_mid, p_mid, d1u, d1v)
                    n = d1u.Crossed(d1v)
                    if n.Magnitude() > 1e-9:
                        n.Normalize()
                        if face.Orientation() == TopAbs_REVERSED:
                            n.Reverse()
                        ax_loc = cyl.Location()
                        # Vector from surface point to axis line (in XY)
                        to_axis = np.array([ax_loc.X() - p_mid.X(), ax_loc.Y() - p_mid.Y(), 0.0])
                        n_xy = np.array([n.X(), n.Y(), 0.0])
                        is_concave = float(np.dot(n_xy, to_axis)) > 0.0
                        if is_concave:
                            rad = float(cyl.Radius())
                            arc_deg = math.degrees(abs(u1 - u0))
                            props = GProp_GProps()
                            BRepGProp.SurfaceProperties_s(face, props)
                            # Full circular bore (>= 350°) is a drilled hole; partial arc is a milled corner fillet
                            entry = {
                                "center_xy_mm": [round(ax_loc.X(), 3), round(ax_loc.Y(), 3)],
                                "radius_mm": round(rad, 4),
                                "arc_deg": round(arc_deg, 1),
                                "height_mm": round(abs(v1 - v0), 3),
                            }
                            if arc_deg >= 350.0:
                                drilled_holes.append(entry)
                            else:
                                concave_fillets.append(entry)
        exp.Next()

    undersized_fillets = [f for f in concave_fillets if f["radius_mm"] < min_radius_mm - 0.01]
    all_radii = [0.0 for _ in sharp_concave_edges] + [f["radius_mm"] for f in concave_fillets]
    min_measured = min(all_radii) if all_radii else min_radius_mm

    return {
        "min_internal_radius_mm": round(min_measured, 4),
        "sharp_concave_edge_count": len(sharp_concave_edges),
        "sharp_concave_edges": sharp_concave_edges[:10],
        "concave_fillet_count": len(concave_fillets),
        "undersized_fillet_count": len(undersized_fillets),
        "undersized_fillets": undersized_fillets[:10],
        "drilled_hole_count": len(drilled_holes),
    }


def _detect_cnc_undercuts(
    mesh: trimesh.Trimesh,
    machining_setups: list[str] | None = None,
) -> dict[str, Any]:
    """Check multi-setup CNC tool accessibility for every face against declared ``machining_setups``.

    A face is machinable if at least one declared setup axis ``d`` satisfies either:
    - end-milling access: ``dot(n, d) > 0.05`` with unblocked ray along ``+d``; or
    - side-flute milling access: ``-0.05 <= dot(n, d) <= 0.18`` with unblocked ray along ``+d``.
    When only ``["+z", "-z"]`` are declared, pure vertical walls (``|n_z| <= 0.05``) retain
    exact 3-axis compatibility while any shadowed ceiling/floor (including closed side holes or
    T-slot chambers) is strictly flagged as an undercut.
    """
    setups = _normalize_machining_setups(machining_setups)
    normals = mesh.face_normals
    areas = mesh.area_faces
    centers = mesh.triangles_center
    n_faces = len(mesh.faces)

    if n_faces == 0:
        return {"machining_setups": setups, "undercut_area_mm2": 0.0, "undercut_face_count": 0, "samples": []}

    only_z_setups = set(setups).issubset({"+z", "-z"})
    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)

    # Track whether each face is reachable from at least one declared setup
    reachable = np.zeros(n_faces, dtype=bool)
    if only_z_setups:
        # Pure vertical walls are side-milled along +/-Z; only non-vertical faces need +/-Z visibility test
        reachable[np.abs(normals[:, 2]) <= 0.05] = True

    for s in setups:
        d = _SETUP_VECTORS[s]
        dots = normals @ d
        # End-milling (dot > 0.05) or side-flute milling parallel to spindle (-0.05 <= dot <= 0.18)
        if only_z_setups:
            cand_mask = (~reachable) & (dots > 0.05)
        else:
            cand_mask = (~reachable) & (dots >= -0.05)
        idxs = np.where(cand_mask)[0]
        if len(idxs) == 0:
            continue
        origins = centers[idxs] + normals[idxs] * 0.02
        dirs = np.tile(d, (len(idxs), 1))
        blocked = intersector.intersects_any(origins, dirs)
        reachable[idxs[~blocked]] = True

    undercut_idxs = np.where(~reachable)[0]
    undercut_area = float(np.sum(areas[undercut_idxs])) if len(undercut_idxs) > 0 else 0.0
    undercut_samples: list[dict[str, Any]] = []
    for bi in undercut_idxs[:10]:
        undercut_samples.append(
            {
                "normal": [round(float(x), 3) for x in normals[bi]],
                "center_mm": [round(float(x), 3) for x in centers[bi]],
                "area_mm2": round(float(areas[bi]), 3),
            }
        )

    return {
        "machining_setups": setups,
        "undercut_area_mm2": round(undercut_area, 3),
        "undercut_face_count": int(len(undercut_idxs)),
        "samples": undercut_samples,
    }


def _detect_3axis_undercuts(mesh: trimesh.Trimesh) -> dict[str, Any]:
    """Backward-compatible alias for pure 2-setup (+Z / -Z) 3-axis undercut detection."""
    return _detect_cnc_undercuts(mesh, ["+z", "-z"])


def _inspect_side_milled_corners(
    shape: cq.Shape,
    mesh: trimesh.Trimesh,
    machining_setups: list[str],
    min_radius_mm: float,
) -> dict[str, Any]:
    """Inspect concave corners along every declared horizontal side-milling axis (CNC-05).

    Detects:
    1. Any unfilleted sharp concave edge parallel to a horizontal setup axis ``d`` that is
       accessible from ``+d`` and NOT jointly machinable by a ``+Z`` or ``-Z`` flat endmill
       (distinguishing true side-milled port corners from cavity ceiling-to-wall 90° edges).
    2. All concave cylindrical fillet faces parallel to ``d`` accessible from ``+d``, verifying
       every radius ``R >= min_radius_mm`` (default 0.40 mm for Ø0.8 mm precision micro-endmill).
    """
    side_setups = [s for s in machining_setups if s in ("+x", "-x", "+y", "-y")]
    if not side_setups:
        return {
            "applicable": False,
            "side_setups": [],
            "min_side_radius_mm": min_radius_mm,
            "sharp_concave_edge_count": 0,
            "sharp_concave_edges": [],
            "concave_fillet_count": 0,
            "undersized_fillet_count": 0,
            "undersized_fillets": [],
        }

    solid = shape.wrapped
    classifier = BRepClass3d_SolidClassifier(solid)
    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    z_setups = [s for s in machining_setups if s in ("+z", "-z")]

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(solid, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    sharp_concave_edges: list[dict[str, Any]] = []
    for i in range(1, edge_face_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_face_map.FindKey(i))
        adaptor = BRepAdaptor_Curve(edge)
        if adaptor.GetType() != GeomAbs_Line:
            continue
        u0, u1 = adaptor.FirstParameter(), adaptor.LastParameter()
        if abs(u1 - u0) < 0.25:
            continue
        p0, p1 = adaptor.Value(u0), adaptor.Value(u1)
        vec = np.array([p1.X() - p0.X(), p1.Y() - p0.Y(), p1.Z() - p0.Z()], dtype=np.float64)
        length = float(np.linalg.norm(vec))
        if length < 0.25:
            continue
        dir_v = vec / length

        matching_setups = [s for s in side_setups if abs(float(np.dot(dir_v, _SETUP_VECTORS[s]))) > 0.98]
        if not matching_setups:
            continue

        faces_list = edge_face_map.FindFromIndex(i)
        if faces_list.Extent() != 2:
            continue
        f1 = TopoDS.Face_s(faces_list.First())
        f2 = TopoDS.Face_s(faces_list.Last())

        p_mid = adaptor.Value(0.5 * (u0 + u1))
        n1 = _face_outward_normal_at_point(f1, p_mid)
        n2 = _face_outward_normal_at_point(f2, p_mid)
        if n1 is None or n2 is None:
            continue
        if float(np.clip(np.dot(n1, n2), -1.0, 1.0)) > 0.96:
            continue

        # Concavity test (both +/- (n1 - n2) step inside solid)
        eps = 0.08
        d_a = n1 - n2
        d_b = -n1 + n2
        na, nb = float(np.linalg.norm(d_a)), float(np.linalg.norm(d_b))
        if na < 1e-6 or nb < 1e-6:
            continue
        d_a /= na
        d_b /= nb
        classifier.Perform(gp_Pnt(p_mid.X() + eps * d_a[0], p_mid.Y() + eps * d_a[1], p_mid.Z() + eps * d_a[2]), 1e-5)
        st_a = classifier.State()
        classifier.Perform(gp_Pnt(p_mid.X() + eps * d_b[0], p_mid.Y() + eps * d_b[1], p_mid.Z() + eps * d_b[2]), 1e-5)
        st_b = classifier.State()
        if not (st_a == TopAbs_IN and st_b == TopAbs_IN):
            continue

        # Step slightly into the open-air bisector (n1 + n2) off the concave corner
        bis = n1 + n2
        bn = float(np.linalg.norm(bis))
        if bn < 1e-6:
            continue
        bis /= bn
        probe_air = np.array([p_mid.X(), p_mid.Y(), p_mid.Z()], dtype=np.float64) + bis * 0.08

        # Check if reachable from at least one matching horizontal side setup
        reachable_side = [
            s for s in matching_setups
            if not intersector.intersects_any(probe_air[None, :], _SETUP_VECTORS[s][None, :])[0]
        ]
        if not reachable_side:
            continue

        # Exclude floor/ceiling-to-wall 90° edges already machinable by a single +Z/-Z flat endmill
        machinable_by_z = False
        for zs in z_setups:
            zd = _SETUP_VECTORS[zs]
            if float(np.dot(n1, zd)) >= -0.05 and float(np.dot(n2, zd)) >= -0.05:
                if not intersector.intersects_any(probe_air[None, :], zd[None, :])[0]:
                    machinable_by_z = True
                    break
        if machinable_by_z:
            continue

        sharp_concave_edges.append(
            {
                "setup": reachable_side[0],
                "at_mm": [round(p_mid.X(), 3), round(p_mid.Y(), 3), round(p_mid.Z(), 3)],
                "length_mm": round(length, 3),
                "radius_mm": 0.0,
            }
        )

    # 2. Inspect cylindrical fillet faces parallel to each horizontal side setup axis
    concave_fillets: list[dict[str, Any]] = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax_dir = cyl.Axis().Direction()
            ax_vec = np.array([ax_dir.X(), ax_dir.Y(), ax_dir.Z()], dtype=np.float64)
            matching_setups = [s for s in side_setups if abs(float(np.dot(ax_vec, _SETUP_VECTORS[s]))) > 0.98]
            if matching_setups:
                u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
                if abs(v1 - v0) > 0.2:
                    u_mid, v_mid = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                    p_mid = gp_Pnt()
                    d1u, d1v = gp_Vec(), gp_Vec()
                    surf.D1(u_mid, v_mid, p_mid, d1u, d1v)
                    n = d1u.Crossed(d1v)
                    if n.Magnitude() > 1e-9:
                        n.Normalize()
                        if face.Orientation() == TopAbs_REVERSED:
                            n.Reverse()
                        n_vec = np.array([n.X(), n.Y(), n.Z()], dtype=np.float64)
                        ax_loc = cyl.Location()
                        # Component of (ax_loc - p_mid) perpendicular to cylinder axis
                        rel = np.array([ax_loc.X() - p_mid.X(), ax_loc.Y() - p_mid.Y(), ax_loc.Z() - p_mid.Z()], dtype=np.float64)
                        to_axis = rel - float(np.dot(rel, ax_vec)) * ax_vec
                        is_concave = float(np.dot(n_vec, to_axis)) > 0.0
                        if is_concave:
                            probe_air = np.array([p_mid.X(), p_mid.Y(), p_mid.Z()], dtype=np.float64) + n_vec * 0.05
                            reachable_side = [
                                s for s in matching_setups
                                if not intersector.intersects_any(probe_air[None, :], _SETUP_VECTORS[s][None, :])[0]
                            ]
                            if reachable_side:
                                rad = float(cyl.Radius())
                                arc_deg = math.degrees(abs(u1 - u0))
                                concave_fillets.append(
                                    {
                                        "setup": reachable_side[0],
                                        "center_mm": [round(ax_loc.X(), 3), round(ax_loc.Y(), 3), round(ax_loc.Z(), 3)],
                                        "radius_mm": round(rad, 4),
                                        "arc_deg": round(arc_deg, 1),
                                        "depth_mm": round(abs(v1 - v0), 3),
                                    }
                                )
        exp.Next()

    undersized_fillets = [f for f in concave_fillets if f["radius_mm"] < min_radius_mm - 0.01]
    all_radii = [0.0 for _ in sharp_concave_edges] + [f["radius_mm"] for f in concave_fillets]
    min_measured = min(all_radii) if all_radii else min_radius_mm

    return {
        "applicable": True,
        "side_setups": side_setups,
        "min_side_radius_mm": round(min_measured, 4),
        "sharp_concave_edge_count": len(sharp_concave_edges),
        "sharp_concave_edges": sharp_concave_edges[:10],
        "concave_fillet_count": len(concave_fillets),
        "undersized_fillet_count": len(undersized_fillets),
        "undersized_fillets": undersized_fillets[:10],
    }


def _analyze_cavity_aspect_ratio(mesh: trimesh.Trimesh, sample_count: int = 900) -> dict[str, Any]:
    """Measure milled slot/channel/pocket depth-to-width aspect ratio via opposing-wall raycasting."""
    normals = mesh.face_normals
    vert_idxs = np.where(np.abs(normals[:, 2]) < 0.08)[0]
    if len(vert_idxs) == 0:
        return {"max_aspect_ratio": 0.0, "worst_channel": None}

    areas = mesh.area_faces[vert_idxs]
    if float(np.sum(areas)) <= 0:
        return {"max_aspect_ratio": 0.0, "worst_channel": None}

    rng = np.random.default_rng(101)
    probs = areas / np.sum(areas)
    chosen = rng.choice(vert_idxs, size=min(sample_count, max(300, len(vert_idxs) * 2)), p=probs)
    tris = mesh.triangles[chosen]
    u = np.sqrt(rng.random(len(chosen)))[:, None]
    v = rng.random(len(chosen))[:, None]
    pts = (1.0 - u) * tris[:, 0, :] + u * (1.0 - v) * tris[:, 1, :] + u * v * tris[:, 2, :]
    ns = normals[chosen]

    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    # Cast OUTWARD into air to find opposing vertical pocket/channel wall
    origins = pts + ns * 0.02
    locs, idx_ray, idx_tri = intersector.intersects_location(origins, ns, multiple_hits=False)

    max_ar = 0.0
    worst: dict[str, Any] | None = None
    zmin_part, zmax_part = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])

    # Collect candidate opposing-wall pairs (width <= 12 mm -> slot/channel/narrow pocket)
    cand_mids: list[np.ndarray] = []
    cand_widths: list[float] = []
    for loc, r_i, t_i in zip(locs, idx_ray, idx_tri):
        hit_n = mesh.face_normals[t_i]
        if float(np.dot(hit_n, ns[r_i])) < -0.85:
            w = float(np.linalg.norm(loc - pts[r_i]))
            if 0.2 < w <= 12.0:
                cand_mids.append(0.5 * (loc + pts[r_i]))
                cand_widths.append(w)

    if cand_mids:
        mids_arr = np.array(cand_mids, dtype=np.float64)
        up_dirs = np.tile(np.array([0.0, 0.0, 1.0]), (len(mids_arr), 1))
        dn_dirs = np.tile(np.array([0.0, 0.0, -1.0]), (len(mids_arr), 1))

        up_locs, up_rays, _ = intersector.intersects_location(mids_arr, up_dirs, multiple_hits=False)
        dn_locs, dn_rays, _ = intersector.intersects_location(mids_arr, dn_dirs, multiple_hits=False)

        up_hit_z: dict[int, float] = {int(r): float(loc[2]) for loc, r in zip(up_locs, up_rays)}
        dn_hit_z: dict[int, float] = {int(r): float(loc[2]) for loc, r in zip(dn_locs, dn_rays)}

        for idx, w in enumerate(cand_widths):
            # Ignore full through-holes where both +Z and -Z are open air (depth = wall thickness around hole)
            has_up = idx in up_hit_z
            has_dn = idx in dn_hit_z
            if has_up and not has_dn:
                # Pocket milled from -Z (floor is above at up_hit_z, entry is at zmin_part)
                depth = up_hit_z[idx] - zmin_part
            elif has_dn and not has_up:
                # Pocket/fin channel milled from +Z (floor is below at dn_hit_z, entry is at zmax_part)
                depth = zmax_part - dn_hit_z[idx]
            elif not has_up and not has_dn:
                # Through-slot: machined from one side or both; conservative depth = half part thickness if 2-setup,
                # or full local wall thickness around slot (measure local wall Z extent ~ min(roof, floor))
                continue
            else:
                # Both blocked (undercut cavity)
                depth = up_hit_z[idx] - dn_hit_z[idx]

            if depth <= 0.2:
                continue
            ar = depth / w
            if ar > max_ar:
                max_ar = ar
                worst = {
                    "midpoint_mm": [round(float(x), 3) for x in mids_arr[idx]],
                    "width_mm": round(w, 3),
                    "depth_mm": round(depth, 3),
                    "aspect_ratio": round(ar, 3),
                }

    return {
        "max_aspect_ratio": round(max_ar, 3),
        "worst_channel": worst,
    }


def audit_cnc_shape(
    shape: cq.Shape,
    part_name: str,
    policy: dict[str, Any],
    tess_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Run real 3-axis / 3+2-axis CNC DFM checks directly on an OpenCASCADE B-Rep solid."""
    min_r_req = float(policy.get("min_internal_corner_radius_mm", 1.5))
    max_ar_req = float(policy.get("max_cavity_aspect_ratio", 4.0))
    forbid_undercuts = bool(policy.get("forbid_3axis_undercuts", True))
    min_wall_req = float(policy.get("min_fin_thickness_mm", policy.get("min_wall_thickness_mm", 1.0)))
    machining_setups = _normalize_machining_setups(policy.get("machining_setups"))
    side_setups = [s for s in machining_setups if s in ("+x", "-x", "+y", "-y")]
    side_min_r_req = float(policy.get("side_milling_min_corner_radius_mm", 0.40))

    corners = _inspect_internal_vertical_corners(shape, min_r_req)
    mesh = shape_to_trimesh(shape, tolerance=tess_tolerance)
    undercuts = _detect_cnc_undercuts(mesh, machining_setups)
    aspect = _analyze_cavity_aspect_ratio(mesh)
    wall = _measure_min_wall_thickness(mesh)

    corners_ok = (
        corners["sharp_concave_edge_count"] == 0
        and corners["undersized_fillet_count"] == 0
        and corners["min_internal_radius_mm"] >= min_r_req - 0.01
    )
    undercuts_ok = (undercuts["undercut_area_mm2"] <= 0.5) if forbid_undercuts else True
    aspect_ok = aspect["max_aspect_ratio"] <= max_ar_req + 0.05
    wall_ok = bool(mesh.is_watertight and wall["min_wall_mm"] >= min_wall_req - 0.03)
    setups_label = "/".join(s.upper() for s in machining_setups)
    is_multisetup = len(side_setups) > 0

    checks = [
        DfmCheck(
            rule_id="CNC-01",
            name=f"Internal Concave Vertical Corner Radius >= {min_r_req:.2f} mm",
            passed=corners_ok,
            measured=corners["min_internal_radius_mm"],
            limit=f">= {min_r_req} mm (0 sharp concave edges)",
            unit="mm",
            message=(
                f"Min internal concave corner R={corners['min_internal_radius_mm']:.3f} mm "
                f"(sharp concave edges={corners['sharp_concave_edge_count']}, "
                f"undersized fillets={corners['undersized_fillet_count']})"
            ),
            details=corners,
        ),
        DfmCheck(
            rule_id="CNC-02",
            name=(
                f"3+2 Multi-Setup ({setups_label}) Undercut Free"
                if is_multisetup
                else "3-Axis (+Z/-Z) Undercut Free"
            ),
            passed=undercuts_ok,
            measured=undercuts["undercut_area_mm2"],
            limit="<= 0.5 mm^2",
            unit="mm^2",
            message=f"CNC ({setups_label}) shadowed undercut area = {undercuts['undercut_area_mm2']:.3f} mm²",
            details=undercuts,
        ),
        DfmCheck(
            rule_id="CNC-03",
            name=f"Pocket / Slot Depth-to-Width Aspect Ratio <= {max_ar_req:.1f}",
            passed=aspect_ok,
            measured=aspect["max_aspect_ratio"],
            limit=f"<= {max_ar_req}",
            unit="ratio",
            message=f"Max milled channel/pocket aspect ratio = {aspect['max_aspect_ratio']:.2f} (limit <= {max_ar_req:.1f})",
            details=aspect,
        ),
        DfmCheck(
            rule_id="CNC-04",
            name=f"Minimum Aluminum Wall / Fin Thickness >= {min_wall_req:.2f} mm",
            passed=wall_ok,
            measured=wall["min_wall_mm"],
            limit=f">= {min_wall_req}",
            unit="mm",
            message=f"Min measured aluminum wall/fin thickness = {wall['min_wall_mm']:.3f} mm (limit >= {min_wall_req:.2f} mm)",
            details=wall,
        ),
    ]

    side_corners_info: dict[str, Any] | None = None
    if is_multisetup:
        side_corners_info = _inspect_side_milled_corners(shape, mesh, machining_setups, side_min_r_req)
        side_ok = (
            side_corners_info["sharp_concave_edge_count"] == 0
            and side_corners_info["undersized_fillet_count"] == 0
            and side_corners_info["min_side_radius_mm"] >= side_min_r_req - 0.01
        )
        checks.append(
            DfmCheck(
                rule_id="CNC-05",
                name=f"Side-Milled Port Concave Corner Radius >= {side_min_r_req:.2f} mm",
                passed=side_ok,
                measured=side_corners_info["min_side_radius_mm"],
                limit=f">= {side_min_r_req} mm (0 sharp concave side edges)",
                unit="mm",
                message=(
                    f"Min side-milled concave corner R={side_corners_info['min_side_radius_mm']:.3f} mm "
                    f"across {'/'.join(s.upper() for s in side_setups)} "
                    f"(sharp edges={side_corners_info['sharp_concave_edge_count']}, "
                    f"fillets={side_corners_info['concave_fillet_count']}, "
                    f"undersized={side_corners_info['undersized_fillet_count']})"
                ),
                details=side_corners_info,
            )
        )

    return build_dfm_report(
        process="cnc_3axis",
        part_name=part_name,
        checks=checks,
        summary={
            "volume_mm3": round(float(mesh.volume), 2) if mesh.is_watertight else 0.0,
            "is_watertight": bool(mesh.is_watertight),
            "machining_setups": machining_setups,
            "setup_count": len(machining_setups),
            "concave_fillets": corners["concave_fillet_count"],
            "side_concave_fillets": side_corners_info["concave_fillet_count"] if side_corners_info else 0,
            "drilled_holes": corners["drilled_hole_count"],
        },
    )
