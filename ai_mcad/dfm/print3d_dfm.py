"""Real geometric DFM auditor for 3D Printing (FDM / SLA / SLS).

Performs true mesh & B-Rep checks (never fake passes):
1. Watertight / closed manifold volume check
2. Minimum wall thickness via opposing-normal ray casting across sampled surface points
3. Overhang angle > max_overhang_angle_deg (default 45°) in true print build orientation
4. Unsupported horizontal bridge span & floating island detection
"""

from __future__ import annotations

import math
from typing import Any

import cadquery as cq
import numpy as np
import trimesh

from ..geometry import shape_to_trimesh
from .common import DfmCheck, build_dfm_report


def _orient_mesh_for_print(mesh: trimesh.Trimesh, build_up: tuple[float, float, float]) -> trimesh.Trimesh:
    """Rotate & shift mesh so build_up maps to +Z and lowest vertex rests on Z=0 build plate."""
    m = mesh.copy()
    up = np.array(build_up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(up, target), -1.0, 1.0))
    if dot < -0.9999:
        # 180° flip about X axis (top shell printed upside-down)
        rot = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
        m.apply_transform(rot)
    elif dot < 0.9999:
        axis = np.cross(up, target)
        angle = math.acos(dot)
        rot = trimesh.transformations.rotation_matrix(angle, axis)
        m.apply_transform(rot)
    # Shift bottom to Z=0
    zmin = float(m.bounds[0][2])
    m.apply_translation([0.0, 0.0, -zmin])
    return m


def _measure_min_wall_thickness(mesh: trimesh.Trimesh, sample_count: int = 1200) -> dict[str, Any]:
    """Cast inward rays from surface samples to measure true local wall thickness."""
    if len(mesh.faces) == 0 or not mesh.is_watertight:
        return {"min_wall_mm": 0.0, "p02_wall_mm": 0.0, "samples_hit": 0, "worst_point": None}

    rng = np.random.default_rng(42)
    # Deterministic area-weighted sampling
    areas = mesh.area_faces
    probs = areas / np.sum(areas)
    face_ids = rng.choice(len(mesh.faces), size=sample_count, p=probs)
    tris = mesh.triangles[face_ids]
    u = np.sqrt(rng.random(sample_count))[:, None]
    v = rng.random(sample_count)[:, None]
    pts = (1.0 - u) * tris[:, 0, :] + u * (1.0 - v) * tris[:, 1, :] + u * v * tris[:, 2, :]
    normals = mesh.face_normals[face_ids]

    # Nudge slightly inward along -normal so ray doesn't self-hit the origin triangle
    eps = 1e-3
    origins = pts - normals * eps
    directions = -normals

    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    locs, idx_ray, idx_tri = intersector.intersects_location(origins, directions, multiple_hits=False)

    # Filter to genuine opposing-wall hits (where hit normal opposes origin normal, i.e. dot < -0.75)
    # This avoids grazing bevel/fillet corners falsely registering near-zero chord lengths while
    # accurately catching thin walls, fins, ribs, floors, roofs, and boss rings.
    thicknesses: list[float] = []
    worst_pt: list[float] | None = None
    min_t = float("inf")

    for loc, r_i, t_i in zip(locs, idx_ray, idx_tri):
        hit_n = mesh.face_normals[t_i]
        orig_n = normals[r_i]
        if float(np.dot(hit_n, orig_n)) < -0.75:
            dist = float(np.linalg.norm(loc - pts[r_i]))
            if dist > 0.05:  # exclude numerical self-hit noise
                thicknesses.append(dist)
                if dist < min_t:
                    min_t = dist
                    worst_pt = [round(float(c), 3) for c in pts[r_i]]

    if not thicknesses:
        return {"min_wall_mm": 0.0, "p02_wall_mm": 0.0, "samples_hit": 0, "worst_point": None}

    arr = np.array(thicknesses, dtype=np.float64)
    return {
        "min_wall_mm": round(float(np.min(arr)), 3),
        "p02_wall_mm": round(float(np.percentile(arr, 2)), 3),
        "median_wall_mm": round(float(np.median(arr)), 3),
        "samples_hit": int(len(arr)),
        "worst_point": worst_pt,
    }


def _analyze_overhangs_and_bridges(
    mesh: trimesh.Trimesh,
    max_overhang_deg: float,
    max_bridge_span_mm: float,
    build_plate_tol_mm: float = 0.25,
) -> dict[str, Any]:
    """Inspect every downward-facing triangle above the build plate.

    Classification:
    - On build plate (all vertices z <= build_plate_tol_mm): supported by bed, OK.
    - Nearly horizontal downward face (angle from horizontal <= 5°, i.e. n_z <= -0.996):
      candidate BRIDGE or floating overhang! Group connected triangles into planar patches:
      * Find boundary edges shared with vertical/supporting walls (not coplanar downward faces).
      * If a patch has supporting anchor edges on opposing sides, compute shortest clear span
        across the patch; compare against max_bridge_span_mm.
      * If a patch is cantilevered / floating (supported on <= 1 side, or span > max_bridge_span_mm),
        flag as bridge/overhang violation!
    - Sloped downward face (n_z < -1e-4 and n_z > -0.996):
      overhang angle from vertical = arcsin(-n_z) in degrees (0° = vertical wall, 45° = 45° chamfer,
      90° = flat overhang). Flag if angle > max_overhang_deg + 0.5°!
    """
    normals = mesh.face_normals
    areas = mesh.area_faces
    tris = mesh.triangles  # (N, 3, 3)

    # Tolerance: 0.5 deg for tessellated 45° chamfers/fillets
    slope_limit_rad = math.radians(max_overhang_deg + 0.5)
    min_nz_for_slope = -math.sin(slope_limit_rad)

    sloped_overhang_area = 0.0
    worst_overhang_deg = 0.0
    worst_overhang_pt: list[float] | None = None
    bridge_face_indices: list[int] = []

    for i in range(len(mesh.faces)):
        nz = float(normals[i, 2])
        if nz >= -1e-4:
            continue
        tri_z = tris[i, :, 2]
        if float(np.max(tri_z)) <= build_plate_tol_mm:
            continue  # resting on build plate

        if nz <= -0.996:
            # Horizontal downward-facing face above build plate -> bridge / ceiling analysis
            bridge_face_indices.append(i)
        else:
            # Sloped downward face
            angle_deg = math.degrees(math.asin(min(1.0, max(0.0, -nz))))
            if nz < min_nz_for_slope:
                sloped_overhang_area += float(areas[i])
                if angle_deg > worst_overhang_deg:
                    worst_overhang_deg = angle_deg
                    c = np.mean(tris[i], axis=0)
                    worst_overhang_pt = [round(float(x), 3) for x in c]

    # Analyze horizontal downward patches (bridges & cantilevered flat ledges)
    bridge_patches: list[dict[str, Any]] = []
    max_measured_bridge_span = 0.0
    unsupported_flat_area = 0.0

    if bridge_face_indices:
        # Build adjacency among bridge faces (same Z within 0.15 mm and sharing an edge)
        bset = set(bridge_face_indices)
        adj: dict[int, set[int]] = {fi: set() for fi in bridge_face_indices}
        for pair in mesh.face_adjacency:
            a, b = int(pair[0]), int(pair[1])
            if a in bset and b in bset:
                za = float(np.mean(tris[a, :, 2]))
                zb = float(np.mean(tris[b, :, 2]))
                if abs(za - zb) < 0.15:
                    adj[a].add(b)
                    adj[b].add(a)

        # Map each undirected vertex-index edge to faces that contain it (to find support walls)
        edge_to_faces: dict[tuple[int, int], list[int]] = {}
        for fi, face in enumerate(mesh.faces):
            for e0, e1 in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                ek = (int(e0), int(e1)) if e0 < e1 else (int(e1), int(e0))
                edge_to_faces.setdefault(ek, []).append(fi)

        visited: set[int] = set()
        for start in bridge_face_indices:
            if start in visited:
                continue
            stack = [start]
            comp: list[int] = []
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                stack.extend(adj[cur] - visited)

            patch_area = float(sum(areas[fi] for fi in comp))
            if patch_area < 0.05:
                continue

            comp_set = set(comp)
            patch_pts = tris[comp].reshape(-1, 3)
            z_level = float(np.mean(patch_pts[:, 2]))
            dx = float(np.max(patch_pts[:, 0]) - np.min(patch_pts[:, 0]))
            dy = float(np.max(patch_pts[:, 1]) - np.min(patch_pts[:, 1]))

            # Inspect boundary edges of this flat downward patch.
            # An edge is anchored (supported from below) if its adjacent non-patch face
            # extends BELOW z_level (i.e. a supporting vertical/sloped wall rising from the bed).
            supported_edge_dirs: list[np.ndarray] = []
            supported_edge_mids: list[np.ndarray] = []
            for fi in comp:
                face = mesh.faces[fi]
                for e0, e1 in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                    ek = (int(e0), int(e1)) if e0 < e1 else (int(e1), int(e0))
                    other_faces = [f for f in edge_to_faces.get(ek, []) if f not in comp_set]
                    if not other_faces:
                        continue
                    for ofi in other_faces:
                        other_zmin = float(np.min(tris[ofi, :, 2]))
                        if other_zmin < z_level - 0.15:
                            p0, p1 = mesh.vertices[e0][:2], mesh.vertices[e1][:2]
                            vec = p1 - p0
                            L = float(np.linalg.norm(vec))
                            if L > 0.05:
                                # Outward 2D normal of edge
                                supported_edge_dirs.append(np.array([-vec[1] / L, vec[0] / L]))
                                supported_edge_mids.append(0.5 * (p0 + p1))

            # Determine if bridge has opposing anchors (anchored on >= 2 distinct opposing sides)
            has_opposing_support = False
            best_span = max(dx, dy)
            if len(supported_edge_mids) >= 2:
                mids = np.array(supported_edge_mids)
                # Check span along X (if anchors exist on both low-X and high-X ends)
                # and along Y (if anchors exist on both low-Y and high-Y ends)
                xmin, xmax = float(np.min(patch_pts[:, 0])), float(np.max(patch_pts[:, 0]))
                ymin, ymax = float(np.min(patch_pts[:, 1])), float(np.max(patch_pts[:, 1]))
                has_x_both = (
                    dx > 0.1
                    and np.any(mids[:, 0] <= xmin + 0.25)
                    and np.any(mids[:, 0] >= xmax - 0.25)
                )
                has_y_both = (
                    dy > 0.1
                    and np.any(mids[:, 1] <= ymin + 0.25)
                    and np.any(mids[:, 1] >= ymax - 0.25)
                )
                if has_x_both and has_y_both:
                    has_opposing_support = True
                    best_span = min(dx, dy)
                elif has_x_both:
                    has_opposing_support = True
                    best_span = dx
                elif has_y_both:
                    has_opposing_support = True
                    best_span = dy

            is_cantilever_or_floating = not has_opposing_support
            span_val = round(best_span, 3)
            if is_cantilever_or_floating:
                unsupported_flat_area += patch_area
                worst_overhang_deg = 90.0
                if worst_overhang_pt is None:
                    c = np.mean(patch_pts, axis=0)
                    worst_overhang_pt = [round(float(x), 3) for x in c]
            else:
                max_measured_bridge_span = max(max_measured_bridge_span, span_val)

            bridge_patches.append(
                {
                    "z_mm": round(z_level, 3),
                    "dx_mm": round(dx, 3),
                    "dy_mm": round(dy, 3),
                    "area_mm2": round(patch_area, 3),
                    "supported_bridge": has_opposing_support,
                    "bridge_span_mm": span_val,
                }
            )

    total_overhang_area = round(sloped_overhang_area + unsupported_flat_area, 3)
    return {
        "sloped_overhang_area_mm2": round(sloped_overhang_area, 3),
        "unsupported_flat_overhang_area_mm2": round(unsupported_flat_area, 3),
        "total_overhang_area_mm2": total_overhang_area,
        "worst_overhang_angle_deg": round(worst_overhang_deg, 2),
        "worst_overhang_point": worst_overhang_pt,
        "max_bridge_span_mm": round(max_measured_bridge_span, 3),
        "bridge_patches": bridge_patches,
    }


def audit_print3d_mesh(
    mesh: trimesh.Trimesh,
    part_name: str,
    policy: dict[str, Any],
    build_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    process: str = "fdm_3d_print",
) -> dict[str, Any]:
    """Run real 3D-printing DFM audit directly on a Trimesh."""
    oriented = _orient_mesh_for_print(mesh, build_up)

    min_wall_req = float(policy.get("min_wall_thickness_mm", 1.2))
    max_oh_deg = float(policy.get("max_overhang_angle_deg", 45.0))
    max_oh_area = float(policy.get("max_overhang_area_mm2", 1.0))
    max_bridge_mm = float(policy.get("max_bridge_span_mm", 15.0))
    req_watertight = bool(policy.get("require_watertight", True))

    is_wt = bool(oriented.is_watertight)
    is_winding = bool(oriented.is_winding_consistent)
    vol_mm3 = round(float(oriented.volume), 3) if is_wt else 0.0

    checks: list[DfmCheck] = [
        DfmCheck(
            rule_id="P3D-01",
            name="Watertight & Manifold Solid",
            passed=(is_wt and is_winding and vol_mm3 > 0.0) if req_watertight else True,
            measured={"is_watertight": is_wt, "is_winding_consistent": is_winding, "volume_mm3": vol_mm3},
            limit={"is_watertight": True, "volume_mm3": "> 0"},
            message="Mesh is closed, watertight, and manifold" if (is_wt and is_winding and vol_mm3 > 0) else "Mesh is NOT watertight or has non-manifold/inverted faces",
        )
    ]

    wall_stats = _measure_min_wall_thickness(oriented)
    min_wall = wall_stats["min_wall_mm"]
    checks.append(
        DfmCheck(
            rule_id="P3D-02",
            name="Minimum Wall Thickness",
            passed=(is_wt and min_wall >= min_wall_req - 0.03),
            measured=min_wall,
            limit=f">= {min_wall_req}",
            unit="mm",
            message=f"Minimum measured wall thickness {min_wall:.3f} mm (limit >= {min_wall_req:.2f} mm)",
            details=wall_stats,
        )
    )

    oh_stats = _analyze_overhangs_and_bridges(oriented, max_oh_deg, max_bridge_mm)
    checks.append(
        DfmCheck(
            rule_id="P3D-03",
            name=f"Overhang Angle <= {max_oh_deg:.0f}°",
            passed=(oh_stats["total_overhang_area_mm2"] <= max_oh_area),
            measured={
                "overhang_area_mm2": oh_stats["total_overhang_area_mm2"],
                "worst_angle_deg": oh_stats["worst_overhang_angle_deg"],
            },
            limit=f"area <= {max_oh_area} mm^2 at angle > {max_oh_deg}°",
            unit="deg/mm^2",
            message=(
                f"Overhang area > {max_oh_deg:.0f}° is {oh_stats['total_overhang_area_mm2']:.3f} mm² "
                f"(worst angle {oh_stats['worst_overhang_angle_deg']:.1f}°)"
            ),
            details={
                "sloped_overhang_area_mm2": oh_stats["sloped_overhang_area_mm2"],
                "unsupported_flat_overhang_area_mm2": oh_stats["unsupported_flat_overhang_area_mm2"],
                "worst_overhang_point": oh_stats["worst_overhang_point"],
            },
        )
    )

    checks.append(
        DfmCheck(
            rule_id="P3D-04",
            name="Unsupported Bridge Span",
            passed=(oh_stats["max_bridge_span_mm"] <= max_bridge_mm + 0.05),
            measured=oh_stats["max_bridge_span_mm"],
            limit=f"<= {max_bridge_mm}",
            unit="mm",
            message=f"Max horizontal bridge span {oh_stats['max_bridge_span_mm']:.3f} mm (limit <= {max_bridge_mm:.2f} mm)",
            details={"bridge_patches": oh_stats["bridge_patches"]},
        )
    )

    return build_dfm_report(
        process=process,
        part_name=part_name,
        checks=checks,
        summary={
            "triangles": int(len(oriented.faces)),
            "volume_mm3": vol_mm3,
            "build_up": list(build_up),
            "print_bbox_mm": [round(float(x), 3) for x in (oriented.bounds[1] - oriented.bounds[0])],
        },
    )


def audit_print3d_shape(
    shape: cq.Shape,
    part_name: str,
    policy: dict[str, Any],
    build_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    process: str = "fdm_3d_print",
    tess_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Tessellate an OpenCASCADE B-Rep solid and run real 3D-printing DFM checks."""
    mesh = shape_to_trimesh(shape, tolerance=tess_tolerance)
    return audit_print3d_mesh(mesh, part_name=part_name, policy=policy, build_up=build_up, process=process)
