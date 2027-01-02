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

from functools import lru_cache
import json
import math
import re
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Ax1, gp_Dir, gp_Lin, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from .geometry import (
    build_pcb_brep,
    make_box,
    make_cylinder,
    make_port_profile_polygon_2d,
    make_port_profile_solid,
    solid_bbox_mm,
)
from .hardware import is_hardware_part_name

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


def _compose_rigid_trsf(
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    rot_origin: tuple[float, float, float] | None = None,
    rot_axis: tuple[float, float, float] | None = None,
    rot_deg: float = 0.0,
) -> gp_Trsf:
    """Build an OpenCASCADE rigid-body transformation: rotate around axis then translate."""
    trsf_t = gp_Trsf()
    if abs(dx) > 1e-9 or abs(dy) > 1e-9 or abs(dz) > 1e-9:
        trsf_t.SetTranslation(gp_Vec(dx, dy, dz))
    if rot_origin is not None and rot_axis is not None and abs(rot_deg) > 1e-6:
        trsf_r = gp_Trsf()
        trsf_r.SetRotation(
            gp_Ax1(gp_Pnt(*rot_origin), gp_Dir(*rot_axis)),
            math.radians(rot_deg),
        )
        trsf_t.Multiply(trsf_r)
    return trsf_t


def _extract_face_bboxes(shape: cq.Shape) -> np.ndarray:
    """Extract per-face AABBs (N x 6) of a B-Rep shape for exact lossless broadphase culling."""
    rows: list[tuple[float, float, float, float, float, float]] = []
    exp = TopExp_Explorer(shape.wrapped, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        b = Bnd_Box()
        BRepBndLib.Add_s(f, b)
        rows.append(b.Get())
        exp.Next()
    if not rows:
        return np.empty((0, 6), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _pcb_pose_interference(
    pcb_items: list[tuple[str, cq.Shape]],
    enc_shape: cq.Shape,
    enc_bbox: tuple[float, float, float, float, float, float],
    trsf: gp_Trsf,
    *,
    face_bboxes: np.ndarray | None = None,
    classifier: BRepClass3d_SolidClassifier | None = None,
    hint_blocker: str | None = None,
) -> tuple[float, str | None]:
    """Return (first_collision_vol_mm3, blocker_name) for a transformed PCB pose against an enclosure shell.

    Uses zero-copy OCCT ``TopLoc_Location`` movement + lossless per-face AABB broadphase culling
    (verified via point-in-solid classifier when zero boundary faces overlap) so interior cavity
    components are proven collision-free in microseconds while every boundary-touching component
    undergoes exact ``BRepAlgoAPI_Common`` volume integration.
    """
    loc = TopLoc_Location(trsf)
    tol = 1e-4

    def _check_one(pname: str, pshape: cq.Shape) -> float:
        moved_w = pshape.wrapped.Moved(loc)
        mbb = _fast_bbox(moved_w)
        if not _bboxes_overlap(mbb, enc_bbox, tol=tol):
            return 0.0
        if face_bboxes is not None and len(face_bboxes) > 0:
            overlaps_face = bool(
                np.any(
                    (face_bboxes[:, 3] > mbb[0] + tol)
                    & (mbb[3] > face_bboxes[:, 0] + tol)
                    & (face_bboxes[:, 4] > mbb[1] + tol)
                    & (mbb[4] > face_bboxes[:, 1] + tol)
                    & (face_bboxes[:, 5] > mbb[2] + tol)
                    & (mbb[5] > face_bboxes[:, 2] + tol)
                )
            )
            if not overlaps_face:
                if classifier is not None:
                    cx = 0.5 * (mbb[0] + mbb[3])
                    cy = 0.5 * (mbb[1] + mbb[4])
                    cz = 0.5 * (mbb[2] + mbb[5])
                    classifier.Perform(gp_Pnt(cx, cy, cz), 1e-4)
                    if classifier.State() != TopAbs_IN:
                        return 0.0
                else:
                    return 0.0
        moved_cq = cq.Shape.cast(moved_w)
        return brep_intersection_volume_mm3(moved_cq, enc_shape)

    if hint_blocker is not None:
        for pname, pshape in pcb_items:
            if pname == hint_blocker:
                vol = _check_one(pname, pshape)
                if vol > 0.0:
                    return vol, pname
                break

    for pname, pshape in pcb_items:
        if pname == hint_blocker:
            continue
        vol = _check_one(pname, pshape)
        if vol > 0.0:
            return vol, pname
    return 0.0, None


def verify_dfa_insertion(
    pcb: dict[str, Any],
    enclosure_solids: dict[str, cq.Shape],
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Real kinematic Design-for-Assembly (DFA) PCB insertion path verification.

    Verifies that the complete PCB (substrate + all components) can physically assemble into
    each enclosure shell without B-Rep collision along a continuous rigid-body trajectory:
      1. ``vertical_drop``: straight translation along +Z (into base) or -Z (into top cover).
      2. ``slide_and_drop``: 1-axis or 2-axis sequential horizontal disengage inside cavity
         followed by vertical extraction (e.g. 3+2 CNC armor or folded sheet-metal cover).
      3. ``tilted_slide_in``: angled rigid-body insertion (tilt 3°..15° about an engaging side
         wall edge) withdrawing protruding side connectors diagonally before vertical drop.
    Every sampled pose along the accepted path is verified with exact OpenCASCADE B-Rep
    boolean intersection == 0.0 mm³.
    """
    board = contract["board"]
    bw, bh, bt = float(board["width_mm"]), float(board["height_mm"]), float(board["thickness_mm"])
    pcb_items: list[tuple[str, cq.Shape]] = [("PCB_SUBSTRATE", pcb["substrate"])] + list(pcb["components"].items())
    pcb_bbs = [_fast_bbox(s.wrapped) for _, s in pcb_items]
    pcb_xmin = min(b[0] for b in pcb_bbs)
    pcb_ymin = min(b[1] for b in pcb_bbs)
    pcb_zmin = min(b[2] for b in pcb_bbs)
    pcb_xmax = max(b[3] for b in pcb_bbs)
    pcb_ymax = max(b[4] for b in pcb_bbs)
    pcb_zmax = max(b[5] for b in pcb_bbs)

    # Order slide axes by actual PCB protrusion so the natural disengage direction is tested first
    protrude_score = {
        "north": max(0.0, -pcb_ymin),      # South protrusion -> slide North (+Y)
        "south": max(0.0, pcb_ymax - bh),  # North protrusion -> slide South (-Y)
        "east": max(0.0, -pcb_xmin),       # West protrusion  -> slide East (+X)
        "west": max(0.0, pcb_xmax - bw),   # East protrusion  -> slide West (-X)
    }
    slide_axes_ordered = sorted(
        (
            ("east", 1.0, 0.0),
            ("west", -1.0, 0.0),
            ("north", 0.0, 1.0),
            ("south", 0.0, -1.0),
        ),
        key=lambda item: -protrude_score[item[0]],
    )

    shell_rows: list[dict[str, Any]] = []

    for enc_name, enc_shape in enclosure_solids.items():
        enc_bbox = _fast_bbox(enc_shape.wrapped)
        enc_face_bbs = _extract_face_bboxes(enc_shape)
        enc_classifier = BRepClass3d_SolidClassifier(enc_shape.wrapped)

        # Fast-reject: if seated pose (0,0,0) already interferes, the shell is immediately un-insertable
        vol0, blk0 = _pcb_pose_interference(
            pcb_items,
            enc_shape,
            enc_bbox,
            gp_Trsf(),
            face_bboxes=enc_face_bbs,
            classifier=enc_classifier,
        )
        if vol0 > 0.0:
            shell_rows.append(
                {
                    "part": enc_name,
                    "insertable": False,
                    "insertion_mode": "blocked",
                    "direction": None,
                    "tilt_deg": None,
                    "slide_mm": None,
                    "steps_verified": 1,
                    "blocker": blk0,
                }
            )
            continue

        name_l = enc_name.lower()
        if any(k in name_l for k in ("bottom", "base", "tray", "lower", "insert", "rubber_foot", "rubber_feet")):
            z_candidates = (1.0,)
        elif any(k in name_l for k in ("top", "cover", "armor", "lid", "light_pipe", "thermal_pad", "upper")):
            z_candidates = (-1.0,)
        elif "standoff" in name_l:
            z_candidates = (1.0,)
        else:
            z_candidates = (1.0, -1.0)

        found: dict[str, Any] | None = None
        last_blocker: str | None = None

        for z_sign in z_candidates:
            z_clear = (enc_bbox[5] - pcb_zmin + 4.0) if z_sign > 0 else (pcb_zmax - enc_bbox[2] + 4.0)
            z_clear = max(12.0, z_clear)
            z_steps = [s for s in (0.4, 1.4, 3.5, 7.5, 13.5, 21.0) if s < z_clear] + [z_clear]

            def _pose_hit(tr: gp_Trsf) -> tuple[float, str | None]:
                nonlocal last_blocker
                v, b = _pcb_pose_interference(
                    pcb_items,
                    enc_shape,
                    enc_bbox,
                    tr,
                    face_bboxes=enc_face_bbs,
                    classifier=enc_classifier,
                    hint_blocker=last_blocker,
                )
                if b is not None:
                    last_blocker = b
                return v, b

            def _vertical_clear(dx: float, dy: float, rot_origin=None, rot_axis=None, rot_deg: float = 0.0) -> tuple[bool, int, str | None]:
                cnt = 0
                for zs in z_steps:
                    tr = _compose_rigid_trsf(dx, dy, z_sign * zs, rot_origin, rot_axis, rot_deg)
                    vol, blk = _pose_hit(tr)
                    cnt += 1
                    if vol > 0.0:
                        return False, cnt, blk
                return True, cnt, None

            # Stage 1: Pure vertical drop
            ok_v, steps_v, blk_v = _vertical_clear(0.0, 0.0)
            if ok_v:
                found = {
                    "part": enc_name,
                    "insertable": True,
                    "insertion_mode": "vertical_drop",
                    "extract_axis": "+z" if z_sign > 0 else "-z",
                    "direction": "vertical",
                    "tilt_deg": 0.0,
                    "slide_mm": [0.0, 0.0],
                    "steps_verified": steps_v,
                    "max_interference_mm3": 0.0,
                }
                break

            # Stage 2: 1-axis and 2-axis sequential horizontal slide-and-drop
            slide_dists = (0.18, 0.38, 0.68, 0.95, 1.35, 1.75, 2.25)
            valid_first_slides: list[tuple[str, float, float, int]] = []

            for sname, sx, sy in slide_axes_ordered:
                best_clean_d = 0.0
                for d in slide_dists:
                    # Fast-reject: test target endpoint first, then verify intermediate substeps
                    vol_t, _ = _pose_hit(_compose_rigid_trsf(sx * d, sy * d, 0.0))
                    if vol_t > 0.0:
                        break
                    slide_ok = True
                    sub_cnt = 1
                    for frac in (0.35, 0.70):
                        vol, _ = _pose_hit(_compose_rigid_trsf(sx * d * frac, sy * d * frac, 0.0))
                        sub_cnt += 1
                        if vol > 0.0:
                            slide_ok = False
                            break
                    if not slide_ok:
                        break
                    best_clean_d = d
                    ok_drop, drop_cnt, _ = _vertical_clear(sx * d, sy * d)
                    if ok_drop:
                        found = {
                            "part": enc_name,
                            "insertable": True,
                            "insertion_mode": "slide_and_drop",
                            "extract_axis": "+z" if z_sign > 0 else "-z",
                            "direction": sname,
                            "tilt_deg": 0.0,
                            "slide_mm": [round(sx * d, 3), round(sy * d, 3)],
                            "steps_verified": sub_cnt + drop_cnt,
                            "max_interference_mm3": 0.0,
                        }
                        break
                if found is not None:
                    break
                if best_clean_d > 0.0:
                    valid_first_slides.append((sname, sx * best_clean_d, sy * best_clean_d, 3))

            if found is not None:
                break

            # Stage 2b: 2-axis sequential horizontal slide-and-drop (e.g. corner-engaged sheet-metal cover)
            for sname1, dx1, dy1, c1 in valid_first_slides:
                orth_axes = (
                    (("north", 0.0, 1.0), ("south", 0.0, -1.0))
                    if abs(dx1) > abs(dy1)
                    else (("east", 1.0, 0.0), ("west", -1.0, 0.0))
                )
                for sname2, sx2, sy2 in orth_axes:
                    for d2 in (0.45, 0.90, 1.55, 2.20):
                        vol_t2, _ = _pose_hit(_compose_rigid_trsf(dx1 + sx2 * d2, dy1 + sy2 * d2, 0.0))
                        if vol_t2 > 0.0:
                            break
                        s2_ok = True
                        for frac in (0.35, 0.70):
                            vol, _ = _pose_hit(_compose_rigid_trsf(dx1 + sx2 * d2 * frac, dy1 + sy2 * d2 * frac, 0.0))
                            if vol > 0.0:
                                s2_ok = False
                                break
                        if not s2_ok:
                            break
                        ok_drop, drop_cnt, _ = _vertical_clear(dx1 + sx2 * d2, dy1 + sy2 * d2)
                        if ok_drop:
                            found = {
                                "part": enc_name,
                                "insertable": True,
                                "insertion_mode": "slide_and_drop",
                                "extract_axis": "+z" if z_sign > 0 else "-z",
                                "direction": f"{sname1}+{sname2}",
                                "tilt_deg": 0.0,
                                "slide_mm": [round(dx1 + sx2 * d2, 3), round(dy1 + sy2 * d2, 3)],
                                "steps_verified": c1 + 3 + drop_cnt,
                                "max_interference_mm3": 0.0,
                            }
                            break
                    if found is not None:
                        break
                if found is not None:
                    break

            if found is not None:
                break

            # Stage 3: Tilted rigid-body slide-in (theta in [3, 6, 9, 12, 15] deg)
            z_piv = 0.0 if z_sign > 0 else (bt + 1.6)
            tilt_specs = sorted(
                (
                    ("west", (0.0, bh * 0.5, z_piv), (0.0, 1.0, 0.0), -1.0, 1.0, 0.0, protrude_score["east"]),
                    ("east", (bw, bh * 0.5, z_piv), (0.0, 1.0, 0.0), +1.0, -1.0, 0.0, protrude_score["west"]),
                    ("south", (bw * 0.5, 0.0, z_piv), (1.0, 0.0, 0.0), +1.0, 0.0, 1.0, protrude_score["north"]),
                    ("north", (bw * 0.5, bh, z_piv), (1.0, 0.0, 0.0), -1.0, 0.0, -1.0, protrude_score["south"]),
                ),
                key=lambda item: -item[6],
            )
            for wall_name, piv_o, piv_ax, ang_sgn_pos, pdx, pdy, _score in tilt_specs:
                ang_sgn = ang_sgn_pos if z_sign > 0 else -ang_sgn_pos
                for theta in (3.0, 6.0, 9.0, 12.0, 15.0):
                    # Try both 2-phase horizontal disengage (dz_factor=0.0, ideal for top covers with closed side ports)
                    # and simultaneous diagonal chord pull (dz_factor=0.45, ideal for bottom trays with card slots).
                    for pull_d, dz_factor in ((0.95, 0.0), (1.45, 0.0), (1.35, 0.45), (2.20, 0.45)):
                        z_start = dz_factor * pull_d
                        tr_end = _compose_rigid_trsf(
                            pdx * pull_d, pdy * pull_d, z_sign * z_start, piv_o, piv_ax, ang_sgn * theta
                        )
                        vol_end, _ = _pose_hit(tr_end)
                        if vol_end > 0.0:
                            continue
                        traj_ok = True
                        step_cnt = 1
                        if dz_factor == 0.0:
                            # Coupled planar tilt + horizontal disengage (dz=0): pulls closed side port
                            # cleanly out of its wall aperture while rotating the opposite edge clear.
                            for frac in (0.20, 0.45, 0.72):
                                tr = _compose_rigid_trsf(
                                    pdx * pull_d * frac,
                                    pdy * pull_d * frac,
                                    0.0,
                                    piv_o,
                                    piv_ax,
                                    ang_sgn * theta * frac,
                                )
                                vol, _ = _pose_hit(tr)
                                step_cnt += 1
                                if vol > 0.0:
                                    traj_ok = False
                                    break
                        else:
                            for frac in (0.20, 0.45, 0.72):
                                cur_deg = ang_sgn * theta * frac
                                cur_dx = pdx * pull_d * frac
                                cur_dy = pdy * pull_d * frac
                                cur_dz = z_sign * (dz_factor * pull_d * frac)
                                tr = _compose_rigid_trsf(cur_dx, cur_dy, cur_dz, piv_o, piv_ax, cur_deg)
                                vol, _ = _pose_hit(tr)
                                step_cnt += 1
                                if vol > 0.0:
                                    traj_ok = False
                                    break
                        if not traj_ok:
                            continue
                        for zs in (z_start + 1.2, z_start + 3.5, z_start + 8.0, z_start + 15.0, z_clear + 4.0):
                            tr = _compose_rigid_trsf(
                                pdx * pull_d, pdy * pull_d, z_sign * zs, piv_o, piv_ax, ang_sgn * theta
                            )
                            vol, _ = _pose_hit(tr)
                            step_cnt += 1
                            if vol > 0.0:
                                traj_ok = False
                                break
                        if traj_ok:
                            found = {
                                "part": enc_name,
                                "insertable": True,
                                "insertion_mode": "tilted_slide_in",
                                "extract_axis": "+z" if z_sign > 0 else "-z",
                                "direction": wall_name,
                                "tilt_deg": theta,
                                "slide_mm": [round(pdx * pull_d, 3), round(pdy * pull_d, 3)],
                                "steps_verified": step_cnt,
                                "max_interference_mm3": 0.0,
                            }
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is not None:
                break

        if found is None:
            shell_rows.append(
                {
                    "part": enc_name,
                    "insertable": False,
                    "insertion_mode": "blocked",
                    "direction": None,
                    "tilt_deg": None,
                    "slide_mm": None,
                    "steps_verified": 0,
                    "blocker": last_blocker,
                }
            )
        else:
            shell_rows.append(found)

    return {
        "passed": all(r["insertable"] for r in shell_rows),
        "shells": shell_rows,
    }


def _match_commercial_plug_spec(port: dict[str, Any]) -> dict[str, Any] | None:
    """Identify standard commercial cable plug overmold geometry from port contract metadata."""
    pid = str(port.get("id") or "")
    kind = str(port.get("package_kind") or "")
    mpn = str(port.get("mpn") or "")
    prof = port.get("opening_profile") or {}
    combined = f"{pid} {kind} {mpn}".upper()

    if prof.get("shape") == "stadium" or re.search(r"USB[_-]?C|USBC|TYPE[_-]?C|USB41(05|10)", combined):
        return {
            "plug_type": "USB-C",
            "overmold_width_mm": 12.0,
            "overmold_height_mm": 6.5,
            "metal_tongue_mm": 6.65,
            "min_effective_engagement_mm": 5.5,
        }
    if prof.get("shape") == "trapezoid" or "HDMI" in combined:
        w = float(prof.get("width_mm", 0.0))
        is_micro = bool(re.search(r"MICRO[_-]?HDMI|HDMI[_-]?D", combined)) or (0.0 < w < 10.0)
        if is_micro:
            return {
                "plug_type": "Micro-HDMI",
                "overmold_width_mm": 10.5,
                "overmold_height_mm": 6.5,
                "metal_tongue_mm": 6.50,
                "min_effective_engagement_mm": 5.2,
            }
        return {
            "plug_type": "HDMI",
            "overmold_width_mm": 20.0,
            "overmold_height_mm": 11.5,
            "metal_tongue_mm": 8.50,
            "min_effective_engagement_mm": 6.5,
        }
    if re.search(r"RJ45|ETHERNET|MAGJACK|\bETH\b|\bGBE\b", combined):
        return {
            "plug_type": "RJ45",
            "overmold_width_mm": 14.5,
            "overmold_height_mm": 13.5,
            "metal_tongue_mm": 12.0,
            "min_effective_engagement_mm": 9.5,
        }
    if re.search(r"USB[23]?|USB_A|USBA", combined):
        return {
            "plug_type": "USB-A",
            "overmold_width_mm": 15.5,
            "overmold_height_mm": 8.5,
            "metal_tongue_mm": 12.0,
            "min_effective_engagement_mm": 9.0,
        }
    return None


def audit_cable_overmold(
    contract: dict[str, Any],
    enclosure_solids: dict[str, cq.Shape],
    port_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit commercial cable plug plastic overmold clearance & remaining insertion depth.

    Honest advisory audit (never hides tight conformal bezels or board-inset connectors):
    - ``clear``: full commercial overmold clears outer wall with full engagement depth.
    - ``slim_boot_advisory``: overmold rests cleanly against the outer conformal wall while
      preserving >= min_effective_engagement_mm of metallic plug insertion.
    - ``blocked``: recess exceeds plug tongue margin or overhanging exterior geometry collides
      with the commercial overmold boot.
    """
    row_by_id = {r["port_id"]: r for r in port_rows}
    structural_solids = [v for k, v in enclosure_solids.items() if not is_hardware_part_name(k)]
    if not structural_solids:
        structural_solids = list(enclosure_solids.values())
    rows: list[dict[str, Any]] = []

    for p in contract.get("ports", []):
        if p.get("category") != "shielded_io":
            continue
        direction = str(p.get("direction") or "")
        if direction not in _SIDE_DIRECTIONS:
            continue
        spec = _match_commercial_plug_spec(p)
        if spec is None:
            continue

        pid = p["id"]
        bb = p["bbox_mm"]
        prof = p.get("opening_profile")
        prow = row_by_id.get(pid) or {}
        recess = float(prow.get("recess_depth_mm") or 0.0)
        eff_ins = round(float(spec["metal_tongue_mm"]) - max(0.0, recess), 3)

        hw = 0.5 * float(spec["overmold_width_mm"])
        hh = 0.5 * float(spec["overmold_height_mm"])
        cs = (
            float(prof["center_s_mm"])
            if prof
            else (0.5 * (bb["ymin"] + bb["ymax"]) if direction in ("east", "west") else 0.5 * (bb["xmin"] + bb["xmax"]))
        )
        cz = (
            0.5 * (float(prof["z_min_mm"]) + float(prof["z_max_mm"]))
            if prof
            else 0.5 * (bb["zmin"] + bb["zmax"])
        )

        # Build two exact B-Rep overmold boxes:
        # 1) outer_probe: starts 0.15 mm outside the local outer wall surface (checks for exterior overhang obstruction)
        # 2) flush_probe: starts 0.15 mm outside connector front face (checks whether boot touches outer panel)
        boot_len = 12.0
        panel_off = max(0.0, recess) + 0.15
        if direction == "east":
            front = float(bb["xmax"])
            outer_probe = make_box(front + panel_off, front + panel_off + boot_len, cs - hw, cs + hw, cz - hh, cz + hh)
            flush_probe = make_box(front + 0.15, front + 0.15 + boot_len, cs - hw, cs + hw, cz - hh, cz + hh)
        elif direction == "west":
            front = float(bb["xmin"])
            outer_probe = make_box(front - panel_off - boot_len, front - panel_off, cs - hw, cs + hw, cz - hh, cz + hh)
            flush_probe = make_box(front - 0.15 - boot_len, front - 0.15, cs - hw, cs + hw, cz - hh, cz + hh)
        elif direction == "north":
            front = float(bb["ymax"])
            outer_probe = make_box(cs - hw, cs + hw, front + panel_off, front + panel_off + boot_len, cz - hh, cz + hh)
            flush_probe = make_box(cs - hw, cs + hw, front + 0.15, front + 0.15 + boot_len, cz - hh, cz + hh)
        else:  # south
            front = float(bb["ymin"])
            outer_probe = make_box(cs - hw, cs + hw, front - panel_off - boot_len, front - panel_off, cz - hh, cz + hh)
            flush_probe = make_box(cs - hw, cs + hw, front - 0.15 - boot_len, front - 0.15, cz - hh, cz + hh)

        outer_hit = round(sum(brep_intersection_volume_mm3(outer_probe, s) for s in structural_solids), 4)
        flush_hit = round(sum(brep_intersection_volume_mm3(flush_probe, s) for s in structural_solids), 4)

        if eff_ins < float(spec["min_effective_engagement_mm"]) or outer_hit > 0.1:
            status = "blocked"
            note = (
                f"Effective plug insertion {eff_ins:.2f} mm < {spec['min_effective_engagement_mm']:.2f} mm "
                f"(recess {recess:.2f} mm) — extended-neck plug or PCB edge shift advised."
                if eff_ins < float(spec["min_effective_engagement_mm"])
                else f"Exterior enclosure geometry interferes with overmold ({outer_hit:.3f} mm³)."
            )
        elif recess > 0.25 and flush_hit > 0.0:
            status = "slim_boot_advisory"
            note = (
                f"Full engagement ({eff_ins:.2f} mm >= {spec['min_effective_engagement_mm']:.2f} mm); "
                f"overmold seats cleanly against conformal outer wall (recess {recess:.2f} mm)."
            )
        else:
            status = "clear"
            note = f"Commercial {spec['plug_type']} overmold completely clear (engagement {eff_ins:.2f} mm)."

        rows.append(
            {
                "port_id": pid,
                "direction": direction,
                "plug_type": spec["plug_type"],
                "overmold_mm": [spec["overmold_width_mm"], spec["overmold_height_mm"]],
                "metal_tongue_mm": spec["metal_tongue_mm"],
                "recess_depth_mm": round(recess, 3),
                "effective_insertion_mm": eff_ins,
                "min_effective_engagement_mm": spec["min_effective_engagement_mm"],
                "exterior_overmold_collision_mm3": outer_hit,
                "panel_contact_mm3": flush_hit,
                "status": status,
                "note": note,
            }
        )

    return {
        "ports_audited": len(rows),
        "clear_count": sum(1 for r in rows if r["status"] == "clear"),
        "slim_boot_advisory_count": sum(1 for r in rows if r["status"] == "slim_boot_advisory"),
        "blocked_count": sum(1 for r in rows if r["status"] == "blocked"),
        "ports": rows,
    }


def _count_solids(shape: cq.Shape | None) -> int:
    """Count individual B-Rep Solid entities inside a shape or compound."""
    if shape is None:
        return 0
    cnt = 0
    exp = TopExp_Explorer(shape.wrapped, TopAbs_SOLID)
    while exp.More():
        cnt += 1
        exp.Next()
    return cnt


def _verify_hardware_parts_present(
    contract: dict[str, Any],
    enclosure_solids: dict[str, cq.Shape],
    ir: dict[str, Any] | None,
    require_hardware: bool | None = None,
) -> dict[str, Any]:
    """Verify required standard mechanical hardware solids are physically present in the assembly."""
    proc = str((ir.get("process") if ir else "") or "")
    known_proc = proc in ("fdm_3d_print", "sla_3d_print", "sls_3d_print", "cnc_3axis", "sheet_metal")
    has_any_hw = any(is_hardware_part_name(k) for k in enclosure_solids)
    applicable = bool(require_hardware) if require_hardware is not None else (known_proc and has_any_hw)

    fasteners_top = _count_solids(enclosure_solids.get("fasteners_top"))
    fasteners_bottom = _count_solids(enclosure_solids.get("fasteners_bottom"))
    extra_fasteners = sum(
        _count_solids(v)
        for k, v in enclosure_solids.items()
        if k not in ("fasteners_top", "fasteners_bottom")
        and any(tok in k.lower() for tok in ("fastener", "screw"))
    )
    fasteners_total = fasteners_top + fasteners_bottom + extra_fasteners
    heat_set_inserts = _count_solids(enclosure_solids.get("heat_set_inserts"))
    pem_standoffs = sum(
        _count_solids(v) for k, v in enclosure_solids.items() if "standoff" in k.lower()
    )
    thermal_pads = _count_solids(enclosure_solids.get("thermal_pads"))
    rubber_feet = _count_solids(enclosure_solids.get("rubber_feet"))
    led_light_pipes = _count_solids(enclosure_solids.get("led_light_pipes"))

    n_mh = len(contract.get("mounting_holes", []))
    n_thermal = len((ir.get("thermal_interfaces") or []) if ir else [])
    has_top_leds = any(
        p.get("category") == "led" and p.get("direction") == "top"
        for p in contract.get("ports", [])
    )

    expected: dict[str, int] = {}
    missing: list[str] = []

    if applicable:
        exp_fasteners = (2 * n_mh) if proc == "sheet_metal" else n_mh
        expected["fasteners"] = exp_fasteners
        if fasteners_total < exp_fasteners:
            missing.append(f"fasteners: got {fasteners_total}, expected {exp_fasteners}")

        if "3d_print" in proc:
            expected["heat_set_inserts"] = n_mh
            if heat_set_inserts < n_mh:
                missing.append(f"heat_set_inserts: got {heat_set_inserts}, expected {n_mh}")

        if proc == "sheet_metal":
            exp_so = 2 * n_mh
            expected["pem_standoffs"] = exp_so
            if pem_standoffs < exp_so:
                missing.append(f"pem_standoffs: got {pem_standoffs}, expected {exp_so}")

        if proc == "cnc_3axis":
            expected["thermal_pads"] = n_thermal
            if thermal_pads < n_thermal:
                missing.append(f"thermal_pads: got {thermal_pads}, expected {n_thermal}")

        expected["rubber_feet"] = 4
        if rubber_feet < 4:
            missing.append(f"rubber_feet: got {rubber_feet}, expected 4")

        if has_top_leds and ("3d_print" in proc or proc == "cnc_3axis"):
            expected["led_light_pipes_min"] = 1
            if led_light_pipes < 1:
                missing.append(f"led_light_pipes: got {led_light_pipes}, expected >= 1")

    counts = {
        "fasteners_top": fasteners_top,
        "fasteners_bottom": fasteners_bottom,
        "fasteners_total": fasteners_total,
        "heat_set_inserts": heat_set_inserts,
        "pem_standoffs": pem_standoffs,
        "thermal_pads": thermal_pads,
        "rubber_feet": rubber_feet,
        "led_light_pipes": led_light_pipes,
    }
    return {
        "applicable": applicable,
        "passed": (len(missing) == 0) if applicable else True,
        "counts": counts,
        "expected": expected,
        "missing": missing,
        "total_hardware_solids": (
            fasteners_total
            + heat_set_inserts
            + pem_standoffs
            + thermal_pads
            + rubber_feet
            + led_light_pipes
        ),
    }


@lru_cache(maxsize=4)
def _load_companion_step_solids(step_path_str: str, mtime_ns: int, size_bytes: int) -> tuple[cq.Solid, ...]:
    """Load and cache immutable companion vendor/AI-EDA STEP solids keyed by resolved path, mtime, and size."""
    step_shape = cq.importers.importStep(step_path_str)
    return tuple(step_shape.solids().vals())


def verify_assembly(
    contract: dict[str, Any],
    enclosure_solids: dict[str, cq.Shape],
    ir: dict[str, Any] | None = None,
    companion_step_path: str | Path | None = None,
    output_path: str | Path | None = None,
    require_hardware: bool | None = None,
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
        sp_res = Path(step_path_str).resolve()
        st_stat = sp_res.stat()
        step_solids = _load_companion_step_solids(str(sp_res), st_stat.st_mtime_ns, st_stat.st_size)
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

    # Separate structural enclosure shells from purchased mechanical hardware / optical accessories.
    # Every hardware part has ALREADY been verified in Steps 1, 1b, 1c (exact 0.0 mm³ interference
    # vs PCB, shells, sibling hardware, and companion vendor STEP) and will be verified in Step 6 (DFA)
    # and Step 8 (hardware_parts_present); structural_solids isolates shell bores, aluminum thermal
    # bosses, outer panel surfaces, and RF openings without masking by silicone pads/feet/light pipes.
    structural_solids: dict[str, cq.Shape] = {
        k: v for k, v in enclosure_solids.items() if not is_hardware_part_name(k)
    } or dict(enclosure_solids)
    light_pipe_shape: cq.Shape | None = enclosure_solids.get("led_light_pipes")

    # 2. Mounting Hole Coaxiality Verification
    enc_cylinders: dict[str, list[dict[str, float]]] = {
        name: _extract_vertical_cylinders(shp) for name, shp in structural_solids.items()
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
        enc_union = list(structural_solids.values())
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
    # Compute global outer bounding box of the structural enclosure shells
    all_bbs = [solid_bbox_mm(s) for s in structural_solids.values()]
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
    for eshp in structural_solids.values():
        inter = IntCurvesFace_ShapeIntersector()
        inter.Load(eshp.wrapped, 1e-4)
        enc_intersectors.append(inter)

    board_w_c = float((contract.get("board") or {}).get("width_mm", 0.0))
    board_h_c = float((contract.get("board") or {}).get("height_mm", 0.0))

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

        # Permanent connector mating-axis consistency check:
        # vertical connectors must NEVER be routed to side wall cutouts; right_angle connectors
        # must NEVER be routed exclusively to top/bottom cutouts.
        mating_orientation = p.get("mating_orientation") or (pir.get("mating_orientation") if pir else None)
        mating_axis_matched: bool | None = None
        if mating_orientation == "vertical":
            mating_axis_matched = direction in ("top", "bottom")
        elif mating_orientation == "right_angle":
            mating_axis_matched = direction in _SIDE_DIRECTIONS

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
            if mating_orientation is not None:
                row_int["mating_orientation"] = mating_orientation
                row_int["mating_axis_matched"] = mating_axis_matched
                row_int["passed"] = bool(row_int["passed"] and mating_axis_matched)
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
                _measure_button_plunger_face_gap_mm(structural_solids, actuation_direction or direction, bb)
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
            if p.get("category") == "led" and style == "viewport" and light_pipe_shape is not None:
                # Optical LED light-pipe assembly fitted: verify the central LED emitter optical column
                # passes cleanly through structural shell bore (>= 0.15 mm radial gap) with zero collision,
                # and verify the transparent light pipe hovers safely above the 0603 LED (>= 0.15 mm).
                cx_led = 0.5 * (bb["xmin"] + bb["xmax"])
                cy_led = 0.5 * (bb["ymin"] + bb["ymax"])
                corridor = make_cylinder(cx_led, cy_led, bb["zmax"] + 0.05, enc_zmax + 8.0, 0.55)
            else:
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

        corridor_targets = (
            list(structural_solids.values())
            if (p.get("category") == "led" and style == "viewport" and light_pipe_shape is not None)
            else list(enclosure_solids.values())
        )
        blocked_vol = sum(brep_intersection_volume_mm3(corridor, eshp) for eshp in corridor_targets)
        min_clr = min(brep_min_distance_mm(corridor, eshp) for eshp in corridor_targets)
        row: dict[str, Any] = {
            "port_id": pid,
            "direction": direction,
            "style": style,
            "measured_clearance_mm": min_clr,
            "corridor_blocked_mm3": round(blocked_vol, 5),
        }
        if prof is not None:
            row["opening_profile_shape"] = prof.get("shape", "rect")
        if p.get("category") == "led" and style == "viewport" and light_pipe_shape is not None and pid in pcb["components"]:
            lp_gap = brep_min_distance_mm(pcb["components"][pid], light_pipe_shape)
            row["light_pipe_gap_mm"] = lp_gap
            port_ok = blocked_vol == 0.0 and min_clr >= 0.15 and lp_gap >= 0.15
        elif upper_corridor is not None:
            side_top_clr = min(brep_min_distance_mm(upper_corridor, eshp) for eshp in corridor_targets)
            port_ok = blocked_vol == 0.0 and min_clr >= 0.05 and side_top_clr >= 0.15
        else:
            port_ok = blocked_vol == 0.0 and min_clr >= 0.15
        if is_button:
            row["actuation_direction"] = actuation_direction
            row["actuation_axis_matched"] = actuation_axis_matched
            row["plunger_face_gap_mm"] = None
            port_ok = port_ok and bool(actuation_axis_matched)
        if mating_orientation is not None:
            row["mating_orientation"] = mating_orientation
            row["mating_axis_matched"] = mating_axis_matched
            port_ok = port_ok and bool(mating_axis_matched)

        # Permanent dual-axis screw-terminal top screwdriver tool-access corridor gate
        tool_dir = p.get("tool_access_direction") or (pir.get("tool_access_direction") if pir else None)
        tool_bb = p.get("tool_access_bbox_mm") or (pir.get("tool_access_bbox_mm") if pir else None)
        if tool_dir == "top" and isinstance(tool_bb, dict):
            tw_x = float(tool_bb["xmax"]) - float(tool_bb["xmin"])
            tw_y = float(tool_bb["ymax"]) - float(tool_bb["ymin"])
            tcx = 0.5 * (float(tool_bb["xmin"]) + float(tool_bb["xmax"]))
            tcy = 0.5 * (float(tool_bb["ymin"]) + float(tool_bb["ymax"]))
            # 3.2 mm vertical screwdriver shaft swept across the screw row (inset 0.35 mm at row ends)
            if direction in ("east", "west"):
                hx_t = min(1.60, max(0.5, 0.5 * tw_x - 0.15))
                hy_t = max(0.5, 0.5 * tw_y - 0.35)
            else:
                hx_t = max(0.5, 0.5 * tw_x - 0.35)
                hy_t = min(1.60, max(0.5, 0.5 * tw_y - 0.15))
            tool_corridor = make_box(
                tcx - hx_t,
                tcx + hx_t,
                tcy - hy_t,
                tcy + hy_t,
                float(tool_bb["zmax"]) + 0.05,
                max(float(tool_bb["zmax"]), enc_zmax) + 10.0,
            )
            tool_blocked = sum(brep_intersection_volume_mm3(tool_corridor, eshp) for eshp in enclosure_solids.values())
            tool_ok = tool_blocked == 0.0
            row["tool_access_direction"] = tool_dir
            row["tool_access_corridor_blocked_mm3"] = round(tool_blocked, 5)
            row["tool_access_passed"] = tool_ok
            port_ok = port_ok and tool_ok
        if p.get("category") in ("shielded_io", "card_slot") and direction in ("east", "west", "south", "north"):
            recess_mm = _measure_port_recess_depth_mm(enc_intersectors, direction, bb, enc_bounds, profile=prof)
            if direction == "east":
                board_inset_mm = max(0.0, board_w_c - float(bb["xmax"]))
            elif direction == "west":
                board_inset_mm = max(0.0, float(bb["xmin"]))
            elif direction == "north":
                board_inset_mm = max(0.0, board_h_c - float(bb["ymax"]))
            else:
                board_inset_mm = max(0.0, float(bb["ymin"]))
            recess_max_eff = RECESS_MAX_MM if board_inset_mm <= 0.2 else round(board_inset_mm + 2.60, 3)
            recess_ok = recess_mm is not None and RECESS_MIN_MM <= recess_mm <= recess_max_eff
            row["recess_depth_mm"] = recess_mm
            if board_inset_mm > 0.2:
                row["board_inset_mm"] = round(board_inset_mm, 3)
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
    non_metallic_tokens = ("light_pipe", "thermal_pad", "rubber_foot", "rubber_feet")
    metallic_solids = {
        k: v for k, v in enclosure_solids.items() if not any(t in k.lower() for t in non_metallic_tokens)
    }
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
            obs_vol = sum(brep_intersection_volume_mm3(rf_col, eshp) for eshp in metallic_solids.values())
            rf_rows.append(
                {
                    "target_id": rf["id"],
                    "obstruction_volume_mm3": round(obs_vol, 5),
                    "passed": obs_vol == 0.0,
                }
            )
    rf_passed = all(r["passed"] for r in rf_rows) if rf_rows else True

    # 6. Real DFA Kinematic Insertion Path Gate
    dfa_insertion = verify_dfa_insertion(pcb, enclosure_solids, contract)

    # 7. Commercial Cable Overmold Audit (honest telemetry & procurement advisory)
    cable_overmold_audit = audit_cable_overmold(contract, enclosure_solids, port_rows)

    # 8. Mechanical Hardware & Fasteners Completeness Gate
    hardware_parts_present = _verify_hardware_parts_present(
        contract, enclosure_solids, ir, require_hardware=require_hardware
    )

    overall_passed = bool(
        total_interference == 0.0
        and total_self_interference == 0.0
        and (companion_check["passed"] if companion_check is not None else True)
        and coaxiality_passed
        and thermal_passed
        and ports_passed
        and rf_passed
        and dfa_insertion["passed"]
        and hardware_parts_present["passed"]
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
        "dfa_insertion": dfa_insertion,
        "cable_overmold_audit": cable_overmold_audit,
        "hardware_parts_present": hardware_parts_present,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report
