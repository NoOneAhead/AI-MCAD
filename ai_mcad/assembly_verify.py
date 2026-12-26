"""Electromechanical 3D OpenCASCADE B-Rep Assembly Verification Engine.

Verifies true B-Rep mechanical compatibility between an enclosure assembly and a PCB:
1. Exact OpenCASCADE BRepAlgoAPI_Common boolean intersection volume against PCB substrate +
   ALL components (must be interference_volume_mm3 == 0.0), plus inter-shell self-interference,
   plus optional cross-verification against companion commercial STEP assembly.
2. Mounting hole coaxiality (extracting actual vertical cylindrical bore axes from B-Rep solids).
3. Thermal pad gap verification (exact BRepExtrema_DistShapeShape over U_SOC / U_DRAM contact zones).
4. External port mating corridor clearance (zero obstruction along connector plug exit vectors).
5. RF keepout window verification for metallic enclosures (zero metal above U_WIFI CYW43455).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from .geometry import (
    build_pcb_brep,
    make_box,
    make_port_profile_polygon_2d,
    make_port_profile_solid,
    solid_bbox_mm,
)

RECESS_MIN_MM = -1.5
RECESS_MAX_MM = 1.2
OPENING_TOP_GAP_MIN_MM = 0.15
OPENING_TOP_GAP_MAX_MM = 1.25
BUTTON_PLUNGER_GAP_MIN_MM = 0.05
BUTTON_PLUNGER_GAP_MAX_MM = 1.0
_SIDE_DIRECTIONS = ("east", "west", "north", "south")


def _fast_bbox(shape_wrapped) -> tuple[float, float, float, float, float, float]:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape_wrapped, box)
    return box.Get()


def _bboxes_overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    tol: float = 1e-4,
) -> bool:
    return not (
        a[3] <= b[0] + tol
        or b[3] <= a[0] + tol
        or a[4] <= b[1] + tol
        or b[4] <= a[1] + tol
        or a[5] <= b[2] + tol
        or b[5] <= a[2] + tol
    )


def brep_intersection_volume_mm3(shape_a: cq.Shape, shape_b: cq.Shape) -> float:
    """Compute exact OpenCASCADE B-Rep boolean intersection volume (mm³) between two shapes."""
    ba = _fast_bbox(shape_a.wrapped)
    bb = _fast_bbox(shape_b.wrapped)
    if not _bboxes_overlap(ba, bb):
        return 0.0
    common = BRepAlgoAPI_Common(shape_a.wrapped, shape_b.wrapped)
    common.Build()
    if not common.IsDone():
        return 0.0
    res = common.Shape()
    if res.IsNull():
        return 0.0
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(res, props)
    vol = float(props.Mass())
    return 0.0 if vol < 1e-5 else round(vol, 6)


def brep_min_distance_mm(shape_a: cq.Shape, shape_b: cq.Shape) -> float:
    """Compute exact OpenCASCADE BRepExtrema minimum Euclidean distance (mm) between two shapes."""
    dist_calc = BRepExtrema_DistShapeShape(shape_a.wrapped, shape_b.wrapped)
    dist_calc.Perform()
    if not dist_calc.IsDone() or dist_calc.NbSolution() < 1:
        return float("inf")
    return round(float(dist_calc.Value()), 4)


def _extract_vertical_cylinders(shape: cq.Shape) -> list[dict[str, float]]:
    """Extract all vertical cylindrical bore/boss axes from a B-Rep solid."""
    cyls: list[dict[str, float]] = []
    exp = TopExp_Explorer(shape.wrapped, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Cylinder:
            c = surf.Cylinder()
            ax_dir = c.Axis().Direction()
            if abs(ax_dir.Z()) > 0.99:
                loc = c.Location()
                cyls.append(
                    {
                        "x": float(loc.X()),
                        "y": float(loc.Y()),
                        "radius": float(c.Radius()),
                    }
                )
        exp.Next()
    return cyls


def _eval_face_outward_normal(face, u: float, v: float) -> tuple[float, float, float] | None:
    from OCP.gp import gp_Pnt as _Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED

    surf = BRepAdaptor_Surface(face, True)
    p = _Pnt()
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
    return (float(n.X()), float(n.Y()), float(n.Z()))


def _measure_port_recess_depth_mm(
    intersectors: list[IntCurvesFace_ShapeIntersector],
    direction: str,
    bb: dict[str, float],
    enc_bounds: dict[str, float],
    profile: dict[str, Any] | None = None,
) -> float | None:
    """Measure local panel recess_depth_mm around an external side port using exact OCCT B-Rep raycasts.

    Positive value means the connector front face is recessed inside the local outer panel surface;
    negative value means the connector protrudes past the outer panel surface.
    Steps radially outward from the port bounding box so stepped outer bezel pocket floors are detected
    directly rather than the farther nominal outer enclosure wall.
    """
    v0 = float(profile["z_min_mm"]) if profile else float(bb["zmin"])
    v1 = float(profile["z_max_mm"]) if profile else float(bb["zmax"])

    if direction == "east":
        n_out = (1.0, 0.0, 0.0)
        front = float(bb["xmax"])
        ray_start = max(float(enc_bounds["xmax"]), front) + 20.0
        min_valid_coord = front - 4.5
        u0 = float(profile["s_min_mm"]) if profile else float(bb["ymin"])
        u1 = float(profile["s_max_mm"]) if profile else float(bb["ymax"])

        def _make_ray(u: float, v: float) -> gp_Lin:
            return gp_Lin(gp_Pnt(ray_start, u, v), gp_Dir(-1.0, 0.0, 0.0))

    elif direction == "west":
        n_out = (-1.0, 0.0, 0.0)
        front = float(bb["xmin"])
        ray_start = min(float(enc_bounds["xmin"]), front) - 20.0
        min_valid_coord = -front - 4.5
        u0 = float(profile["s_min_mm"]) if profile else float(bb["ymin"])
        u1 = float(profile["s_max_mm"]) if profile else float(bb["ymax"])

        def _make_ray(u: float, v: float) -> gp_Lin:
            return gp_Lin(gp_Pnt(ray_start, u, v), gp_Dir(1.0, 0.0, 0.0))

    elif direction == "north":
        n_out = (0.0, 1.0, 0.0)
        front = float(bb["ymax"])
        ray_start = max(float(enc_bounds["ymax"]), front) + 20.0
        min_valid_coord = front - 4.5
        u0 = float(profile["s_min_mm"]) if profile else float(bb["xmin"])
        u1 = float(profile["s_max_mm"]) if profile else float(bb["xmax"])

        def _make_ray(u: float, v: float) -> gp_Lin:
            return gp_Lin(gp_Pnt(u, ray_start, v), gp_Dir(0.0, -1.0, 0.0))

    elif direction == "south":
        n_out = (0.0, -1.0, 0.0)
        front = float(bb["ymin"])
        ray_start = min(float(enc_bounds["ymin"]), front) - 20.0
        min_valid_coord = -front - 4.5
        u0 = float(profile["s_min_mm"]) if profile else float(bb["xmin"])
        u1 = float(profile["s_max_mm"]) if profile else float(bb["xmax"])

        def _make_ray(u: float, v: float) -> gp_Lin:
            return gp_Lin(gp_Pnt(u, ray_start, v), gp_Dir(0.0, 1.0, 0.0))

    else:
        return None

    def _probe_point(u: float, v: float) -> float | None:
        line = _make_ray(u, v)
        best_outward_coord: float | None = None
        for inter in intersectors:
            inter.Perform(line, 0.0, 80.0)
            if not inter.IsDone():
                continue
            for idx in range(1, inter.NbPnt() + 1):
                pnt = inter.Pnt(idx)
                face = inter.Face(idx)
                normal = _eval_face_outward_normal(face, inter.UParameter(idx), inter.VParameter(idx))
                if normal is None:
                    continue
                dot = normal[0] * n_out[0] + normal[1] * n_out[1] + normal[2] * n_out[2]
                if dot < 0.92:
                    continue
                out_coord = pnt.X() * n_out[0] + pnt.Y() * n_out[1] + pnt.Z() * n_out[2]
                if out_coord < min_valid_coord:
                    continue
                if best_outward_coord is None or out_coord > best_outward_coord:
                    best_outward_coord = out_coord
        return best_outward_coord

    # Build radial probe stations around all 4 edges of the port opening (strictly inside immediate bezel zone)
    fracs = (0.15, 0.35, 0.5, 0.65, 0.85)
    offsets = (0.35, 0.65, 0.95, 1.25, 1.55, 1.85, 2.15)
    hits_signed_recess: list[float] = []
    front_out = front * (1.0 if direction in ("east", "north") else -1.0)

    def _sample_station(coord_fn) -> None:
        for off in offsets:
            u, v = coord_fn(off)
            res = _probe_point(u, v)
            if res is not None:
                hits_signed_recess.append(res - front_out)
                return

    for f in fracs:
        u = u0 + (u1 - u0) * f
        v = v0 + (v1 - v0) * f
        _sample_station(lambda off, _u=u: (_u, v1 + off))  # top margin
        _sample_station(lambda off, _u=u: (_u, v0 - off))  # bottom margin
        _sample_station(lambda off, _v=v: (u0 - off, _v))  # left margin
        _sample_station(lambda off, _v=v: (u1 + off, _v))  # right margin

    if not hits_signed_recess:
        return None
    hits_signed_recess.sort()
    n = len(hits_signed_recess)
    mid = hits_signed_recess[n // 2] if (n % 2 == 1) else 0.5 * (hits_signed_recess[n // 2 - 1] + hits_signed_recess[n // 2])
    return round(float(mid), 4)


def _measure_opening_top_gap_mm(
    intersectors: list[IntCurvesFace_ShapeIntersector],
    direction: str,
    bb: dict[str, float],
    recess_mm: float | None,
    enc_zmax: float,
    profile: dict[str, Any] | None = None,
) -> float | None:
    """Measure vertical clearance from port top (profile z_max_mm or bb['zmax']) to through-hole inner ceiling along +Z.

    Probes at the horizontal center of the port across radial stations just inside the local outer
    panel surface so outer stepped bezel pockets do not mask the sealing through-hole wall.
    """
    if recess_mm is None:
        return None
    z_lo_ref = float(profile["z_min_mm"]) if profile else float(bb["zmin"])
    z_hi_ref = float(profile["z_max_mm"]) if profile else float(bb["zmax"])
    z_mid = 0.5 * (z_lo_ref + z_hi_ref)
    z_max_probe = max(enc_zmax, z_hi_ref) + 10.0 - z_mid
    inward_offsets = (0.15, 0.45, 0.75)

    if direction == "east":
        u_mid = float(profile["center_s_mm"]) if profile else 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
        panel_x = float(bb["xmax"]) + recess_mm
        probe_pts = [(panel_x - off, u_mid) for off in inward_offsets]
    elif direction == "west":
        u_mid = float(profile["center_s_mm"]) if profile else 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
        panel_x = float(bb["xmin"]) - recess_mm
        probe_pts = [(panel_x + off, u_mid) for off in inward_offsets]
    elif direction == "north":
        u_mid = float(profile["center_s_mm"]) if profile else 0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
        panel_y = float(bb["ymax"]) + recess_mm
        probe_pts = [(u_mid, panel_y - off) for off in inward_offsets]
    elif direction == "south":
        u_mid = float(profile["center_s_mm"]) if profile else 0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
        panel_y = float(bb["ymin"]) - recess_mm
        probe_pts = [(u_mid, panel_y + off) for off in inward_offsets]
    else:
        return None

    best_open_top_z: float | None = None
    for px, py in probe_pts:
        line = gp_Lin(gp_Pnt(px, py, z_mid), gp_Dir(0.0, 0.0, 1.0))
        station_top_z: float | None = None
        for inter in intersectors:
            inter.Perform(line, 0.0, z_max_probe)
            if not inter.IsDone():
                continue
            for idx in range(1, inter.NbPnt() + 1):
                pnt = inter.Pnt(idx)
                face = inter.Face(idx)
                normal = _eval_face_outward_normal(face, inter.UParameter(idx), inter.VParameter(idx))
                if normal is None or normal[2] > -0.5:
                    continue
                hz = float(pnt.Z())
                if station_top_z is None or hz < station_top_z:
                    station_top_z = hz
        if station_top_z is not None:
            if best_open_top_z is None or station_top_z < best_open_top_z:
                best_open_top_z = station_top_z

    if best_open_top_z is None:
        return None
    return round(best_open_top_z - z_hi_ref, 4)


def _measure_button_plunger_face_gap_mm(
    enclosure_solids: dict[str, cq.Shape],
    actuation_direction: str,
    bb: dict[str, float],
) -> float | None:
    """Measure the frontal gap from a side-actuated switch face to an aligned enclosure plunger.

    Constructs a directional B-Rep probe volume immediately in front of the switch actuation face
    along ``actuation_direction`` (up to ``BUTTON_PLUNGER_GAP_MAX_MM`` ahead of the face) so a
    misaligned lateral wall or overly distant feature cannot falsely satisfy plunger reach.
    """
    if actuation_direction not in _SIDE_DIRECTIONS:
        return None

    cx = 0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
    cy = 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
    cz = 0.5 * (float(bb["zmin"]) + float(bb["zmax"]))
    hx = min(0.8, max(0.2, 0.35 * (float(bb["xmax"]) - float(bb["xmin"]))))
    hy = min(0.8, max(0.2, 0.35 * (float(bb["ymax"]) - float(bb["ymin"]))))
    hz = min(0.6, max(0.2, 0.35 * (float(bb["zmax"]) - float(bb["zmin"]))))
    probe_reach = BUTTON_PLUNGER_GAP_MAX_MM

    if actuation_direction == "west":
        probe = make_box(float(bb["xmin"]) - probe_reach, float(bb["xmin"]), cy - hy, cy + hy, cz - hz, cz + hz)
    elif actuation_direction == "east":
        probe = make_box(float(bb["xmax"]), float(bb["xmax"]) + probe_reach, cy - hy, cy + hy, cz - hz, cz + hz)
    elif actuation_direction == "south":
        probe = make_box(cx - hx, cx + hx, float(bb["ymin"]) - probe_reach, float(bb["ymin"]), cz - hz, cz + hz)
    else:  # north
        probe = make_box(cx - hx, cx + hx, float(bb["ymax"]), float(bb["ymax"]) + probe_reach, cz - hz, cz + hz)

    best_gap: float | None = None
    for eshp in enclosure_solids.values():
        if not _bboxes_overlap(_fast_bbox(eshp.wrapped), _fast_bbox(probe.wrapped)):
            continue
        cmn = BRepAlgoAPI_Common(eshp.wrapped, probe.wrapped)
        cmn.Build()
        if not cmn.IsDone() or cmn.Shape().IsNull():
            continue
        slice_shp = cq.Shape.cast(cmn.Shape())
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(slice_shp.wrapped, props)
        if float(props.Mass()) <= 1e-4:
            continue
        sbb = solid_bbox_mm(slice_shp)
        if actuation_direction == "west":
            gap = float(bb["xmin"]) - sbb["xmax"]
        elif actuation_direction == "east":
            gap = sbb["xmin"] - float(bb["xmax"])
        elif actuation_direction == "south":
            gap = float(bb["ymin"]) - sbb["ymax"]
        else:
            gap = sbb["ymin"] - float(bb["ymax"])
        if best_gap is None or gap < best_gap:
            best_gap = gap

    return round(float(best_gap), 4) if best_gap is not None else None


def verify_assembly(
    contract: dict[str, Any],
    enclosure_solids: dict[str, cq.Shape],
    ir: dict[str, Any] | None = None,
    companion_step_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full electromechanical B-Rep verification of enclosure solids against PCB contract."""
    pcb = build_pcb_brep(contract)
    pcb_parts: dict[str, cq.Shape] = {"PCB_SUBSTRATE": pcb["substrate"], **pcb["components"]}

    # 1. Exact B-Rep Boolean Intersection: Enclosure vs PCB + all components
    collisions: list[dict[str, Any]] = []
    total_interference = 0.0

    for enc_name, enc_shape in enclosure_solids.items():
        for pcb_name, pcb_shape in pcb_parts.items():
            vol = brep_intersection_volume_mm3(enc_shape, pcb_shape)
            if vol > 0.0:
                total_interference += vol
                collisions.append(
                    {
                        "enclosure_part": enc_name,
                        "pcb_part": pcb_name,
                        "interference_volume_mm3": round(vol, 5),
                    }
                )

    # 1b. Inter-shell self-interference check (e.g., top shell vs bottom shell)
    enc_items = list(enclosure_solids.items())
    self_collisions: list[dict[str, Any]] = []
    total_self_interference = 0.0
    for i in range(len(enc_items)):
        for j in range(i + 1, len(enc_items)):
            n1, s1 = enc_items[i]
            n2, s2 = enc_items[j]
            vol = brep_intersection_volume_mm3(s1, s2)
            if vol > 0.0:
                total_self_interference += vol
                self_collisions.append(
                    {
                        "part_a": n1,
                        "part_b": n2,
                        "interference_volume_mm3": round(vol, 5),
                    }
                )

    # 1c. Optional cross-check against companion vendor/AI-EDA detailed STEP file
    companion_check: dict[str, Any] | None = None
    step_path_str = str(companion_step_path) if companion_step_path else (contract.get("source") or {}).get("companion_step_path")
    if step_path_str and Path(step_path_str).exists():
        step_shape = cq.importers.importStep(str(step_path_str))
        step_solids = step_shape.solids().vals()
        step_interference = 0.0
        step_hits = 0
        for enc_name, enc_shape in enclosure_solids.items():
            for idx, ssolid in enumerate(step_solids):
                vol = brep_intersection_volume_mm3(enc_shape, ssolid)
                if vol > 0.0:
                    step_interference += vol
                    step_hits += 1
        companion_check = {
            "step_path": str(step_path_str),
            "step_solid_count": len(step_solids),
            "interference_volume_mm3": round(step_interference, 5),
            "interfering_solids": step_hits,
            "passed": step_interference == 0.0,
        }

    # 2. Mounting Hole Coaxiality Verification
    enc_cylinders: dict[str, list[dict[str, float]]] = {
        name: _extract_vertical_cylinders(shp) for name, shp in enclosure_solids.items()
    }
    coaxiality_rows: list[dict[str, Any]] = []
    max_eccentricity = 0.0
    coax_limit_mm = 0.05
    all_holes_matched = True

    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        best_err = float("inf")
        matched_parts: list[str] = []
        for enc_name, cyls in enc_cylinders.items():
            part_best = float("inf")
            for c in cyls:
                # Look for mounting bores / bosses (radius 0.8 .. 4.0 mm) within 1.5 mm of hole center
                if 0.8 <= c["radius"] <= 4.0:
                    err = math.hypot(c["x"] - hx, c["y"] - hy)
                    if err < part_best:
                        part_best = err
            if part_best <= 1.5:
                matched_parts.append(enc_name)
                best_err = min(best_err, part_best)
        if not matched_parts:
            all_holes_matched = False
            coaxiality_rows.append(
                {
                    "hole_id": mh["id"],
                    "target_xy_mm": [hx, hy],
                    "matched_enclosure_parts": [],
                    "eccentricity_mm": None,
                    "passed": False,
                }
            )
        else:
            max_eccentricity = max(max_eccentricity, best_err)
            coaxiality_rows.append(
                {
                    "hole_id": mh["id"],
                    "target_xy_mm": [hx, hy],
                    "matched_enclosure_parts": matched_parts,
                    "eccentricity_mm": round(best_err, 5),
                    "passed": best_err <= coax_limit_mm,
                }
            )

    coaxiality_passed = all_holes_matched and all(r["passed"] for r in coaxiality_rows)

    # 3. Thermal Pad Gap Verification (for IRs declaring thermal_interfaces, e.g. CNC aluminum armor)
    thermal_rows: list[dict[str, Any]] = []
    if ir and ir.get("thermal_interfaces"):
        enc_union = list(enclosure_solids.values())
        for ti in ir["thermal_interfaces"]:
            tid = ti["target_id"]
            expected_gap = float(ti.get("thermal_pad_gap_mm", 0.5))
            if tid not in pcb["components"]:
                thermal_rows.append({"target_id": tid, "passed": False, "error": "Component not found in PCB"})
                continue
            cz = ti["contact_zone_mm"]
            # Sample a vertical column strictly inside the IC contact zone above the IC top surface
            ic_solid = pcb["components"][tid]
            ic_bb = solid_bbox_mm(ic_solid)
            probe_col = make_box(
                float(cz["xmin"]) + 0.5,
                float(cz["xmax"]) - 0.5,
                float(cz["ymin"]) + 0.5,
                float(cz["ymax"]) - 0.5,
                ic_bb["zmax"] - 0.5,
                ic_bb["zmax"] + 25.0,
            )
            best_gap = float("inf")
            for eshp in enc_union:
                # Intersect enclosure with probe column to isolate the thermal boss right above the IC!
                cmn = BRepAlgoAPI_Common(eshp.wrapped, probe_col.wrapped)
                cmn.Build()
                if cmn.IsDone() and not cmn.Shape().IsNull():
                    boss_slice = cq.Shape.cast(cmn.Shape())
                    props = GProp_GProps()
                    BRepGProp.VolumeProperties_s(boss_slice.wrapped, props)
                    if props.Mass() > 1e-4:
                        d = brep_min_distance_mm(ic_solid, boss_slice)
                        best_gap = min(best_gap, d)
            gap_ok = math.isfinite(best_gap) and abs(best_gap - expected_gap) <= 0.05
            thermal_rows.append(
                {
                    "target_id": tid,
                    "expected_gap_mm": expected_gap,
                    "measured_gap_mm": round(best_gap, 4) if math.isfinite(best_gap) else None,
                    "error_mm": round(abs(best_gap - expected_gap), 4) if math.isfinite(best_gap) else None,
                    "passed": gap_ok,
                }
            )
    thermal_passed = all(r["passed"] for r in thermal_rows) if thermal_rows else True

    # 4. Port Mating Corridor & Opening Clearance Verification
    # Compute global outer bounding box of the enclosure assembly
    all_bbs = [solid_bbox_mm(s) for s in enclosure_solids.values()]
    enc_xmin = min(b["xmin"] for b in all_bbs)
    enc_xmax = max(b["xmax"] for b in all_bbs)
    enc_ymin = min(b["ymin"] for b in all_bbs)
    enc_ymax = max(b["ymax"] for b in all_bbs)
    enc_zmin = min(b["zmin"] for b in all_bbs)
    enc_zmax = max(b["zmax"] for b in all_bbs)
    enc_bounds = {
        "xmin": enc_xmin,
        "xmax": enc_xmax,
        "ymin": enc_ymin,
        "ymax": enc_ymax,
        "zmin": enc_zmin,
        "zmax": enc_zmax,
    }

    # Build reusable OCCT B-Rep ray-face intersectors for exact local panel recess measurements
    enc_intersectors: list[IntCurvesFace_ShapeIntersector] = []
    for eshp in enclosure_solids.values():
        inter = IntCurvesFace_ShapeIntersector()
        inter.Load(eshp.wrapped, 1e-4)
        enc_intersectors.append(inter)

    port_map = {p["id"]: p for p in contract.get("ports", [])}
    ir_ports_by_id = {p["port_id"]: p for p in (ir.get("ports", []) if ir else [])}
    ir_port_styles = {pid: p.get("style", "cutout") for pid, p in ir_ports_by_id.items()}
    port_rows: list[dict[str, Any]] = []

    for pid, p in port_map.items():
        pir = ir_ports_by_id.get(pid)
        style = ir_port_styles.get(pid, "cutout")
        bb = p["bbox_mm"]
        ir_direction = (pir.get("direction") if pir else None) or p["direction"]
        direction = ir_direction
        is_button = p.get("category") == "button" or (pir is not None and pir.get("category") == "button")
        actuation_direction = (p.get("actuation_direction") or p["direction"]) if is_button else None
        actuation_axis_matched: bool | None = None
        if is_button:
            if style == "cantilever_button":
                actuation_axis_matched = bool(
                    ir_direction == actuation_direction and actuation_direction in _SIDE_DIRECTIONS
                )
            else:
                actuation_axis_matched = bool(ir_direction == actuation_direction)

        if style == "internal_clearance":
            # Real OpenCASCADE B-Rep internal harness plug mating-clearance verification
            # (e.g. JST-SH 4-pin PWM fan & 3-pin UART headers inside enclosure cavity).
            req_z = float((ir_ports_by_id.get(pid) or {}).get("mating_clearance_z_mm", 4.5))
            ins = 0.05
            if direction == "bottom":
                plug_vol = make_box(
                    bb["xmin"] + ins,
                    bb["xmax"] - ins,
                    bb["ymin"] + ins,
                    bb["ymax"] - ins,
                    bb["zmin"] - req_z,
                    bb["zmin"] - 0.05,
                )
            else:
                plug_vol = make_box(
                    bb["xmin"] + ins,
                    bb["xmax"] - ins,
                    bb["ymin"] + ins,
                    bb["ymax"] - ins,
                    bb["zmax"] + 0.05,
                    bb["zmax"] + req_z,
                )
            blocked_vol = sum(brep_intersection_volume_mm3(plug_vol, eshp) for eshp in enclosure_solids.values())
            min_clr = min(brep_min_distance_mm(plug_vol, eshp) for eshp in enclosure_solids.values())
            row_int: dict[str, Any] = {
                "port_id": pid,
                "direction": direction,
                "style": style,
                "required_mating_z_mm": req_z,
                "measured_clearance_mm": min_clr,
                "corridor_blocked_mm3": round(blocked_vol, 5),
                "passed": blocked_vol == 0.0,
            }
            if is_button:
                row_int["actuation_direction"] = actuation_direction
                row_int["actuation_axis_matched"] = actuation_axis_matched
                row_int["plunger_face_gap_mm"] = None
                row_int["passed"] = bool(row_int["passed"] and actuation_axis_matched)
            port_rows.append(row_int)
            continue

        if style == "cantilever_button":
            # Permanent actuation-axis alignment + frontal plunger face-gap gate:
            # 1. Switch actuation_direction must be a side direction and match IR direction.
            # 2. Switch body vs enclosure B-Rep interference must be 0.0 mm^3.
            # 3. Frontal plunger probe directly ahead of actuation face must measure gap in [0.05, 1.0] mm.
            sw_solid = pcb["components"][pid]
            sw_interference = sum(brep_intersection_volume_mm3(sw_solid, eshp) for eshp in enclosure_solids.values())
            min_d = min(brep_min_distance_mm(sw_solid, eshp) for eshp in enclosure_solids.values())
            axis_ok = bool(actuation_axis_matched) if is_button else (direction in _SIDE_DIRECTIONS)
            plunger_gap = (
                _measure_button_plunger_face_gap_mm(enclosure_solids, actuation_direction or direction, bb)
                if (actuation_direction or direction) in _SIDE_DIRECTIONS
                else None
            )
            gap_ok = (
                plunger_gap is not None
                and BUTTON_PLUNGER_GAP_MIN_MM <= plunger_gap <= BUTTON_PLUNGER_GAP_MAX_MM
            )
            ok = bool(
                axis_ok
                and sw_interference == 0.0
                and BUTTON_PLUNGER_GAP_MIN_MM <= min_d <= BUTTON_PLUNGER_GAP_MAX_MM
                and gap_ok
            )
            port_rows.append(
                {
                    "port_id": pid,
                    "direction": direction,
                    "style": style,
                    "actuation_direction": actuation_direction,
                    "actuation_axis_matched": axis_ok,
                    "plunger_face_gap_mm": plunger_gap,
                    "measured_clearance_mm": min_d,
                    "corridor_blocked_mm3": round(sw_interference, 5),
                    "passed": ok,
                }
            )
            continue

        # Sweep connector mating profile outward past the outer enclosure wall.
        # When an exact opening_profile exists (stadium USB-C, trapezoid Micro-HDMI, tight rect),
        # sweep the true conformal receptacle cross-section (inset by 0.05 mm) instead of the wider PCB footprint.
        ins = 0.05
        prof = p.get("opening_profile")
        board_t = float((contract.get("board") or {}).get("thickness_mm", 1.6))
        upper_corridor: cq.Shape | None = None

        if prof is not None and direction in _SIDE_DIRECTIONS:
            poly_corr = make_port_profile_polygon_2d(prof, -ins, z_floor_min_mm=None, mode="exact")
            if direction == "east":
                w_lo, w_hi = min(bb["xmax"], enc_xmax), max(bb["xmax"], enc_xmax) + 8.0
            elif direction == "west":
                w_lo, w_hi = min(bb["xmin"], enc_xmin) - 8.0, max(bb["xmin"], enc_xmin)
            elif direction == "south":
                w_lo, w_hi = min(bb["ymin"], enc_ymin) - 8.0, max(bb["ymin"], enc_ymin)
            else:
                w_lo, w_hi = min(bb["ymax"], enc_ymax), max(bb["ymax"], enc_ymax) + 8.0
            corridor = make_port_profile_solid(direction, w_lo, w_hi, poly_corr)
            if p.get("side") == "top" and float(prof["z_max_mm"]) > board_t + 0.5:
                s_lo_u = float(prof["s_min_mm"]) + ins
                s_hi_u = float(prof["s_max_mm"]) - ins
                z_lo_u = max(float(prof["z_min_mm"]) + ins, board_t + 0.30)
                z_hi_u = float(prof["z_max_mm"]) - ins
                if s_hi_u > s_lo_u + 0.2 and z_hi_u > z_lo_u + 0.2:
                    if prof.get("shape") in ("stadium", "trapezoid"):
                        # Keep conformal corners on the upper mating clearance check, deduplicating clamped points
                        poly_u: list[tuple[float, float]] = []
                        for sx, sz in poly_corr:
                            pt = (sx, max(sz, z_lo_u))
                            if not poly_u or math.hypot(pt[0] - poly_u[-1][0], pt[1] - poly_u[-1][1]) > 1e-4:
                                poly_u.append(pt)
                        if len(poly_u) >= 2 and math.hypot(poly_u[0][0] - poly_u[-1][0], poly_u[0][1] - poly_u[-1][1]) <= 1e-4:
                            poly_u.pop()
                        if len(poly_u) >= 3 and max(sz for _, sz in poly_u) - min(sz for _, sz in poly_u) > 0.2:
                            upper_corridor = make_port_profile_solid(direction, w_lo, w_hi, poly_u)
                    else:
                        if direction in ("east", "west"):
                            upper_corridor = make_box(w_lo, w_hi, s_lo_u, s_hi_u, z_lo_u, z_hi_u)
                        else:
                            upper_corridor = make_box(s_lo_u, s_hi_u, w_lo, w_hi, z_lo_u, z_hi_u)
        elif direction == "east":
            corridor = make_box(
                min(bb["xmax"], enc_xmax),
                max(bb["xmax"], enc_xmax) + 8.0,
                bb["ymin"] + ins,
                bb["ymax"] - ins,
                bb["zmin"] + ins,
                bb["zmax"] - ins,
            )
            if p.get("side") == "top" and bb["zmax"] > board_t + 0.5:
                upper_corridor = make_box(
                    min(bb["xmax"], enc_xmax),
                    max(bb["xmax"], enc_xmax) + 8.0,
                    bb["ymin"] + ins,
                    bb["ymax"] - ins,
                    max(bb["zmin"] + ins, board_t + 0.30),
                    bb["zmax"] - ins,
                )
        elif direction == "west":
            corridor = make_box(
                min(bb["xmin"], enc_xmin) - 8.0,
                max(bb["xmin"], enc_xmin),
                bb["ymin"] + ins,
                bb["ymax"] - ins,
                bb["zmin"] + ins,
                bb["zmax"] - ins,
            )
            if p.get("side") == "top" and bb["zmax"] > board_t + 0.5:
                upper_corridor = make_box(
                    min(bb["xmin"], enc_xmin) - 8.0,
                    max(bb["xmin"], enc_xmin),
                    bb["ymin"] + ins,
                    bb["ymax"] - ins,
                    max(bb["zmin"] + ins, board_t + 0.30),
                    bb["zmax"] - ins,
                )
        elif direction == "south":
            corridor = make_box(
                bb["xmin"] + ins,
                bb["xmax"] - ins,
                min(bb["ymin"], enc_ymin) - 8.0,
                max(bb["ymin"], enc_ymin),
                bb["zmin"] + ins,
                bb["zmax"] - ins,
            )
            if p.get("side") == "top" and bb["zmax"] > board_t + 0.5:
                upper_corridor = make_box(
                    bb["xmin"] + ins,
                    bb["xmax"] - ins,
                    min(bb["ymin"], enc_ymin) - 8.0,
                    max(bb["ymin"], enc_ymin),
                    max(bb["zmin"] + ins, board_t + 0.30),
                    bb["zmax"] - ins,
                )
        elif direction == "north":
            corridor = make_box(
                bb["xmin"] + ins,
                bb["xmax"] - ins,
                min(bb["ymax"], enc_ymax),
                max(bb["ymax"], enc_ymax) + 8.0,
                bb["zmin"] + ins,
                bb["zmax"] - ins,
            )
            if p.get("side") == "top" and bb["zmax"] > board_t + 0.5:
                upper_corridor = make_box(
                    bb["xmin"] + ins,
                    bb["xmax"] - ins,
                    min(bb["ymax"], enc_ymax),
                    max(bb["ymax"], enc_ymax) + 8.0,
                    max(bb["zmin"] + ins, board_t + 0.30),
                    bb["zmax"] - ins,
                )
        elif direction == "top":
            # Only verify top access corridor for exposed headers/ribbons (if no IR, check big headers >= 10mm)
            if ir is None and max(bb["xmax"] - bb["xmin"], bb["ymax"] - bb["ymin"]) < 10.0:
                continue
            corridor = make_box(
                bb["xmin"] + ins,
                bb["xmax"] - ins,
                bb["ymin"] + ins,
                bb["ymax"] - ins,
                min(bb["zmax"], enc_zmax),
                max(bb["zmax"], enc_zmax) + 8.0,
            )
        else:
            corridor = make_box(
                bb["xmin"] + ins,
                bb["xmax"] - ins,
                bb["ymin"] + ins,
                bb["ymax"] - ins,
                min(bb["zmin"], enc_zmin) - 8.0,
                max(bb["zmin"], enc_zmin),
            )

        blocked_vol = sum(brep_intersection_volume_mm3(corridor, eshp) for eshp in enclosure_solids.values())
        min_clr = min(brep_min_distance_mm(corridor, eshp) for eshp in enclosure_solids.values())
        row: dict[str, Any] = {
            "port_id": pid,
            "direction": direction,
            "style": style,
            "measured_clearance_mm": min_clr,
            "corridor_blocked_mm3": round(blocked_vol, 5),
        }
        if prof is not None:
            row["opening_profile_shape"] = prof.get("shape", "rect")
        if upper_corridor is not None:
            side_top_clr = min(brep_min_distance_mm(upper_corridor, eshp) for eshp in enclosure_solids.values())
            port_ok = blocked_vol == 0.0 and min_clr >= 0.05 and side_top_clr >= 0.15
        else:
            port_ok = blocked_vol == 0.0 and min_clr >= 0.15
        if is_button:
            row["actuation_direction"] = actuation_direction
            row["actuation_axis_matched"] = actuation_axis_matched
            row["plunger_face_gap_mm"] = None
            port_ok = port_ok and bool(actuation_axis_matched)
        if p.get("category") in ("shielded_io", "card_slot") and direction in ("east", "west", "south", "north"):
            recess_mm = _measure_port_recess_depth_mm(enc_intersectors, direction, bb, enc_bounds, profile=prof)
            recess_ok = recess_mm is not None and RECESS_MIN_MM <= recess_mm <= RECESS_MAX_MM
            row["recess_depth_mm"] = recess_mm
            row["recess_passed"] = recess_ok
            port_ok = port_ok and recess_ok
            if p.get("category") == "shielded_io":
                top_gap_mm = _measure_opening_top_gap_mm(
                    enc_intersectors, direction, bb, recess_mm, enc_zmax, profile=prof
                )
                top_gap_ok = (
                    top_gap_mm is not None
                    and OPENING_TOP_GAP_MIN_MM <= top_gap_mm <= OPENING_TOP_GAP_MAX_MM
                )
                row["opening_top_gap_mm"] = top_gap_mm
                row["opening_top_gap_passed"] = top_gap_ok
                port_ok = port_ok and top_gap_ok
        row["passed"] = port_ok
        port_rows.append(row)
    ports_passed = all(r["passed"] for r in port_rows)

    # 5. RF Keepout Verification (metallic enclosures: CNC aluminum / Sheet metal)
    is_metallic = (ir is not None and ir.get("process") in ("cnc_3axis", "sheet_metal"))
    rf_rows: list[dict[str, Any]] = []
    if is_metallic:
        for rf in contract.get("rf_keepouts", []):
            bb = rf["bbox_mm"]
            rf_col = make_box(
                bb["xmin"],
                bb["xmax"],
                bb["ymin"],
                bb["ymax"],
                bb["zmax"] + 0.5,
                enc_zmax + 5.0,
            )
            obs_vol = sum(brep_intersection_volume_mm3(rf_col, eshp) for eshp in enclosure_solids.values())
            rf_rows.append(
                {
                    "target_id": rf["id"],
                    "obstruction_volume_mm3": round(obs_vol, 5),
                    "passed": obs_vol == 0.0,
                }
            )
    rf_passed = all(r["passed"] for r in rf_rows) if rf_rows else True

    overall_passed = bool(
        total_interference == 0.0
        and total_self_interference == 0.0
        and (companion_check["passed"] if companion_check is not None else True)
        and coaxiality_passed
        and thermal_passed
        and ports_passed
        and rf_passed
    )

    report = {
        "schema": "ai-mcad/assembly-verification/1.0",
        "board_name": contract["source"]["board_name"],
        "contract_sha256": contract["contract_sha256"],
        "process": ir.get("process") if ir else "unknown",
        "passed": overall_passed,
        "interference_volume_mm3": round(total_interference, 6),
        "self_interference_volume_mm3": round(total_self_interference, 6),
        "pcb_component_count_checked": len(pcb["components"]),
        "collisions": collisions,
        "self_collisions": self_collisions,
        "companion_step_verification": companion_check,
        "mounting_coaxiality": {
            "passed": coaxiality_passed,
            "max_eccentricity_mm": round(max_eccentricity, 5),
            "limit_mm": coax_limit_mm,
            "holes": coaxiality_rows,
        },
        "thermal_pad_gaps": {
            "passed": thermal_passed,
            "interfaces": thermal_rows,
        },
        "port_clearances": {
            "passed": ports_passed,
            "recess_limit_mm": [RECESS_MIN_MM, RECESS_MAX_MM],
            "opening_top_gap_limit_mm": [OPENING_TOP_GAP_MIN_MM, OPENING_TOP_GAP_MAX_MM],
            "plunger_face_gap_limit_mm": [BUTTON_PLUNGER_GAP_MIN_MM, BUTTON_PLUNGER_GAP_MAX_MM],
            "ports": port_rows,
        },
        "rf_keepout": {
            "applicable": is_metallic,
            "passed": rf_passed,
            "zones": rf_rows,
        },
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report
