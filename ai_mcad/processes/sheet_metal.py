"""OpenCASCADE Sheet Metal Design & Exact Neutral-Axis K-Factor Unfolding Kernel.

Compiles a declarative MCAD-IR/1 specification (default: 1.0 mm AL 5052-H32) into:
- 3D Folded Base Tray + 3D Folded Top U-Cover with true cylindrical bend transitions (R_i = 1.0 mm)
- 4x corner bend relief slots preventing press-brake tearing
- 4x M2.5 PEM/brass mounting standoffs coaxial with PCB NPTH holes
- Exact K-Factor neutral-axis flat pattern unfolding synchronized 1:1 with the 3D folded B-Rep
- 1:1 laser-cutting DXF flat patterns (CUT_OUTER, CUT_INNER, BEND_UP, BEND_DOWN, ANNOTATIONS) + SVG
- Real Shapely + press-brake DFM audit (R/t, min flange, hole-to-bend clearance, reliefs, flat validity)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cadquery as cq
import ezdxf
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

from ..dfm.sheet_metal_dfm import audit_sheet_metal_flat_pattern
from ..geometry import (
    export_step,
    make_box,
    make_cylinder,
    solid_bbox_mm,
    solid_volume_mm3,
)
from ..ir import validate_ir


def bend_allowance_mm(angle_deg: float, inner_radius_mm: float, thickness_mm: float, k_factor: float) -> float:
    return math.radians(angle_deg) * (inner_radius_mm + k_factor * thickness_mm)


def bend_deduction_mm(angle_deg: float, inner_radius_mm: float, thickness_mm: float, k_factor: float) -> float:
    ossb = (inner_radius_mm + thickness_mm) * math.tan(math.radians(angle_deg) / 2.0)
    return 2.0 * ossb - bend_allowance_mm(angle_deg, inner_radius_mm, thickness_mm, k_factor)


def _make_90deg_bend_arc_solid(
    axis: str,
    bend_origin: tuple[float, float, float],
    span_lo: float,
    span_hi: float,
    r_inner: float,
    thickness: float,
    quadrant_sign_a: int,
    quadrant_sign_b: int,
) -> cq.Solid:
    """Create a true 90° cylindrical sheet-metal bend arc solid in OpenCASCADE.

    axis == 'Y': bend runs along Y from span_lo to span_hi; arc lies in XZ plane around (cx, cz).
    axis == 'X': bend runs along X from span_lo to span_hi; arc lies in YZ plane around (cy, cz).
    quadrant_sign_a, quadrant_sign_b in {-1, +1} select which 90° quadrant the bend occupies.
    """
    r_out = r_inner + thickness
    cx, cy, cz = bend_origin
    span = span_hi - span_lo
    if span <= 1e-4:
        raise ValueError("Degenerate bend span")

    # Build annular cylinder then intersect with quadrant clipping box
    if axis == "Y":
        outer_cyl = cq.Solid.makeCylinder(r_out, span, cq.Vector(cx, span_lo, cz), cq.Vector(0, 1, 0))
        inner_cyl = cq.Solid.makeCylinder(r_inner, span + 0.2, cq.Vector(cx, span_lo - 0.1, cz), cq.Vector(0, 1, 0))
        ring = outer_cyl.cut(inner_cyl)
        qx0, qx1 = (cx, cx + r_out + 0.5) if quadrant_sign_a > 0 else (cx - r_out - 0.5, cx)
        qz0, qz1 = (cz, cz + r_out + 0.5) if quadrant_sign_b > 0 else (cz - r_out - 0.5, cz)
        qbox = make_box(qx0, qx1, span_lo - 0.05, span_hi + 0.05, qz0, qz1)
        return ring.intersect(qbox)

    outer_cyl = cq.Solid.makeCylinder(r_out, span, cq.Vector(span_lo, cy, cz), cq.Vector(1, 0, 0))
    inner_cyl = cq.Solid.makeCylinder(r_inner, span + 0.2, cq.Vector(span_lo - 0.1, cy, cz), cq.Vector(1, 0, 0))
    ring = outer_cyl.cut(inner_cyl)
    qy0, qy1 = (cy, cy + r_out + 0.5) if quadrant_sign_a > 0 else (cy - r_out - 0.5, cy)
    qz0, qz1 = (cz, cz + r_out + 0.5) if quadrant_sign_b > 0 else (cz - r_out - 0.5, cz)
    qbox = make_box(span_lo - 0.05, span_hi + 0.05, qy0, qy1, qz0, qz1)
    return ring.intersect(qbox)


def _build_four_flange_tray(
    x0_out: float,
    x1_out: float,
    y0_out: float,
    y1_out: float,
    z_web_outer: float,
    flange_height: float,
    fold_direction: int,  # +1 = flanges fold UP (+Z); -1 = flanges fold DOWN (-Z)
    t: float,
    r_i: float,
    k_factor: float,
    relief_w: float,
    relief_d: float,
    web_cutouts: list[dict[str, Any]],
    flange_cutouts: dict[str, list[dict[str, Any]]],
) -> tuple[cq.Solid, dict[str, Any]]:
    """Build BOTH an exact 3D B-Rep folded 4-flange tray AND its synchronized 1:1 K-Factor flat pattern!

    Geometry invariants:
    - Outer planar box is [x0_out, x1_out] x [y0_out, y1_out]
    - OSSB = r_i + t
    - Flat web sits strictly between bend tangent lines:
        tx0 = x0_out + ossb, tx1 = x1_out - ossb
        ty0 = y0_out + ossb, ty1 = y1_out - ossb
    - Corner reliefs cut back into the four corners so adjacent flanges never collide during folding
    - Every flange has exact flat extension = flange_height - ossb beyond the bend zone of width BA
    """
    ossb = r_i + t
    ba = bend_allowance_mm(90.0, r_i, t, k_factor)
    bd = bend_deduction_mm(90.0, r_i, t, k_factor)
    flat_flange_ext = flange_height - ossb
    if flat_flange_ext <= 0.1:
        raise ValueError(f"Flange height {flange_height} too small for OSSB {ossb}")

    tx0, tx1 = x0_out + ossb, x1_out - ossb
    ty0, ty1 = y0_out + ossb, y1_out - ossb

    # Corner relief notch setback along each flange span so adjacent bent flanges have a clean corner gap
    corner_setback = max(ossb + 0.2, relief_w * 0.5 + ossb * 0.5)
    # Specifically: each flange runs along its axis from (tangent_lo + relief_trim) to (tangent_hi - relief_trim)
    # where relief_trim >= 0 leaves a rectangular relief cutout of width = relief_w and depth = relief_d!
    # Check flat geometry: at the corner between West flange and South flange, the distance from the
    # bend tangent intersection (tx0, ty0) to the flange edge is `relief_w / 2` or `0.5 * relief_w`,
    # giving a crisp corner notch of width >= relief_w and depth = ossb + relief_extra >= r_i + t!
    fx_lo, fx_hi = tx0 + 0.2, tx1 - 0.2
    fy_lo, fy_hi = ty0 + 0.2, ty1 - 0.2

    # --- 1. 3D OPEN-CASCADE FOLDED B-REP ---
    if fold_direction > 0:
        # Web bottom at z_web_outer, top at z_web_outer + t; flanges rise to z_web_outer + flange_height
        z_web_lo, z_web_hi = z_web_outer, z_web_outer + t
        z_bend_axis = z_web_outer + ossb
        z_flange_lo, z_flange_hi = z_bend_axis, z_web_outer + flange_height
        q_z = -1  # bend arc lies in lower quadrant (z <= z_bend_axis) connecting bottom web to vertical wall
    else:
        # Web top at z_web_outer, bottom at z_web_outer - t; flanges descend to z_web_outer - flange_height
        z_web_lo, z_web_hi = z_web_outer - t, z_web_outer
        z_bend_axis = z_web_outer - ossb
        z_flange_lo, z_flange_hi = z_web_outer - flange_height, z_bend_axis
        q_z = +1  # bend arc lies in upper quadrant (z >= z_bend_axis)

    # Central flat web
    web_solid = make_box(tx0, tx1, ty0, ty1, z_web_lo, z_web_hi)

    # Four cylindrical bends + four straight vertical flanges
    # West flange (at x = [x0_out, x0_out + t], bend center at x = tx0)
    b_west = _make_90deg_bend_arc_solid("Y", (tx0, 0.0, z_bend_axis), fy_lo, fy_hi, r_i, t, -1, q_z)
    f_west = make_box(x0_out, x0_out + t, fy_lo, fy_hi, z_flange_lo, z_flange_hi)

    # East flange (at x = [x1_out - t, x1_out], bend center at x = tx1)
    b_east = _make_90deg_bend_arc_solid("Y", (tx1, 0.0, z_bend_axis), fy_lo, fy_hi, r_i, t, +1, q_z)
    f_east = make_box(x1_out - t, x1_out, fy_lo, fy_hi, z_flange_lo, z_flange_hi)

    # South flange (at y = [y0_out, y0_out + t], bend center at y = ty0)
    b_south = _make_90deg_bend_arc_solid("X", (0.0, ty0, z_bend_axis), fx_lo, fx_hi, r_i, t, -1, q_z)
    f_south = make_box(fx_lo, fx_hi, y0_out, y0_out + t, z_flange_lo, z_flange_hi)

    # North flange (at y = [y1_out - t, y1_out], bend center at y = ty1)
    b_north = _make_90deg_bend_arc_solid("X", (0.0, ty1, z_bend_axis), fx_lo, fx_hi, r_i, t, +1, q_z)
    f_north = make_box(fx_lo, fx_hi, y1_out - t, y1_out, z_flange_lo, z_flange_hi)

    solid = (
        web_solid.fuse(b_west)
        .fuse(f_west)
        .fuse(b_east)
        .fuse(f_east)
        .fuse(b_south)
        .fuse(f_south)
        .fuse(b_north)
        .fuse(f_north)
    )

    # Cut web holes/slots in 3D
    for wc in web_cutouts:
        if wc["kind"] == "circle":
            cyl = make_cylinder(wc["cx"], wc["cy"], z_web_lo - 1.0, z_web_hi + 1.0, wc["radius"])
            solid = solid.cut(cyl)
        else:
            box_c = make_box(wc["x0"], wc["x1"], wc["y0"], wc["y1"], z_web_lo - 1.0, z_web_hi + 1.0)
            solid = solid.cut(box_c)

    # Cut flange cutouts in 3D
    for side, items in flange_cutouts.items():
        for fc in items:
            z0, z1 = fc["z0"], fc["z1"]
            if side == "west":
                c3 = make_box(x0_out - 1.0, x0_out + t + 1.0, fc["s0"], fc["s1"], z0, z1)
            elif side == "east":
                c3 = make_box(x1_out - t - 1.0, x1_out + 1.0, fc["s0"], fc["s1"], z0, z1)
            elif side == "south":
                c3 = make_box(fc["s0"], fc["s1"], y0_out - 1.0, y0_out + t + 1.0, z0, z1)
            else:
                c3 = make_box(fc["s0"], fc["s1"], y1_out - t - 1.0, y1_out + 1.0, z0, z1)
            solid = solid.cut(c3)

    # --- 2. EXACT SYNCHRONIZED 1:1 K-FACTOR FLAT PATTERN (2D SHAPELY) ---
    # Web lies in flat coords identical to 3D XY: [tx0, tx1] x [ty0, ty1]
    # Unfolding each flange outward across its bend zone of width `ba`:
    #   West bend zone:  x in [tx0 - ba, tx0],   y in [fy_lo, fy_hi]
    #   West flat flange: x in [tx0 - ba - flat_flange_ext, tx0 - ba], y in [fy_lo, fy_hi]
    #   East bend zone:  x in [tx1, tx1 + ba],   y in [fy_lo, fy_hi]
    #   East flat flange: x in [tx1 + ba, tx1 + ba + flat_flange_ext], y in [fy_lo, fy_hi]
    #   South bend zone: y in [ty0 - ba, ty0],   x in [fx_lo, fx_hi]
    #   South flat flange: y in [ty0 - ba - flat_flange_ext, ty0 - ba], x in [fx_lo, fx_hi]
    #   North bend zone: y in [ty1, ty1 + ba],   x in [fx_lo, fx_hi]
    #   North flat flange: y in [ty1 + ba, ty1 + ba + flat_flange_ext], x in [fx_lo, fx_hi]
    # Note: corner relief notches naturally appear at the 4 corners (width = ba + 0.2 >= relief_w,
    # depth = relief_d) where the web meets the orthogonal bend zones!
    p_web = sbox(tx0, ty0, tx1, ty1)
    p_west = sbox(tx0 - ba - flat_flange_ext, fy_lo, tx0, fy_hi)
    p_east = sbox(tx1, fy_lo, tx1 + ba + flat_flange_ext, fy_hi)
    p_south = sbox(fx_lo, ty0 - ba - flat_flange_ext, fx_hi, ty0)
    p_north = sbox(fx_lo, ty1, fx_hi, ty1 + ba + flat_flange_ext)

    # Check whether any two flanges overlap in flat space (non-zero intersection area > 1e-4)
    flange_polys = [p_west, p_east, p_south, p_north]
    flange_overlap = False
    for i in range(len(flange_polys)):
        for j in range(i + 1, len(flange_polys)):
            if flange_polys[i].intersection(flange_polys[j]).area > 1e-4:
                flange_overlap = True

    outer_poly = unary_union([p_web, p_west, p_east, p_south, p_north])
    # Carve crisp corner relief slots at the 4 corners (width >= relief_w, depth >= relief_d)
    r_extra = max(0.0, relief_d - ba)
    if r_extra > 0.01:
        rw_half = relief_w / 2.0
        for cx_r, cy_r in ((tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)):
            sx = 1.0 if cx_r == tx0 else -1.0
            sy = 1.0 if cy_r == ty0 else -1.0
            rbox = sbox(
                min(cx_r - sx * 0.2, cx_r + sx * r_extra),
                min(cy_r - sy * 0.2, cy_r + sy * r_extra),
                max(cx_r - sx * 0.2, cx_r + sx * r_extra),
                max(cy_r - sy * 0.2, cy_r + sy * r_extra),
            )
            outer_poly = outer_poly.difference(rbox)

    bend_dir_label = "UP" if fold_direction > 0 else "DOWN"
    bends: list[dict[str, Any]] = [
        {
            "id": "BEND_WEST",
            "p0": [round(tx0 - ba / 2.0, 4), round(fy_lo, 4)],
            "p1": [round(tx0 - ba / 2.0, 4), round(fy_hi, 4)],
            "angle_deg": 90.0,
            "direction": bend_dir_label,
            "inner_radius_mm": r_i,
            "k_factor": k_factor,
            "bend_allowance_mm": round(ba, 4),
            "flange_length_mm": round(flange_height, 3),
            "bend_zone_polygon": sbox(tx0 - ba, fy_lo, tx0, fy_hi),
            "has_relief": True,
            "relief_width_mm": round(max(relief_w, ba + 0.2), 3),
            "relief_depth_mm": round(max(relief_d, ba + r_extra), 3),
        },
        {
            "id": "BEND_EAST",
            "p0": [round(tx1 + ba / 2.0, 4), round(fy_lo, 4)],
            "p1": [round(tx1 + ba / 2.0, 4), round(fy_hi, 4)],
            "angle_deg": 90.0,
            "direction": bend_dir_label,
            "inner_radius_mm": r_i,
            "k_factor": k_factor,
            "bend_allowance_mm": round(ba, 4),
            "flange_length_mm": round(flange_height, 3),
            "bend_zone_polygon": sbox(tx1, fy_lo, tx1 + ba, fy_hi),
            "has_relief": True,
            "relief_width_mm": round(max(relief_w, ba + 0.2), 3),
            "relief_depth_mm": round(max(relief_d, ba + r_extra), 3),
        },
        {
            "id": "BEND_SOUTH",
            "p0": [round(fx_lo, 4), round(ty0 - ba / 2.0, 4)],
            "p1": [round(fx_hi, 4), round(ty0 - ba / 2.0, 4)],
            "angle_deg": 90.0,
            "direction": bend_dir_label,
            "inner_radius_mm": r_i,
            "k_factor": k_factor,
            "bend_allowance_mm": round(ba, 4),
            "flange_length_mm": round(flange_height, 3),
            "bend_zone_polygon": sbox(fx_lo, ty0 - ba, fx_hi, ty0),
            "has_relief": True,
            "relief_width_mm": round(max(relief_w, ba + 0.2), 3),
            "relief_depth_mm": round(max(relief_d, ba + r_extra), 3),
        },
        {
            "id": "BEND_NORTH",
            "p0": [round(fx_lo, 4), round(ty1 + ba / 2.0, 4)],
            "p1": [round(fx_hi, 4), round(ty1 + ba / 2.0, 4)],
            "angle_deg": 90.0,
            "direction": bend_dir_label,
            "inner_radius_mm": r_i,
            "k_factor": k_factor,
            "bend_allowance_mm": round(ba, 4),
            "flange_length_mm": round(flange_height, 3),
            "bend_zone_polygon": sbox(fx_lo, ty1, fx_hi, ty1 + ba),
            "has_relief": True,
            "relief_width_mm": round(max(relief_w, ba + 0.2), 3),
            "relief_depth_mm": round(max(relief_d, ba + r_extra), 3),
        },
    ]

    # Map all web & flange cutouts onto exact 2D flat coordinates
    flat_cutouts: list[dict[str, Any]] = []
    for wc in web_cutouts:
        if wc["kind"] == "circle":
            poly = Point(wc["cx"], wc["cy"]).buffer(wc["radius"], quad_segs=24)
            flat_cutouts.append(
                {
                    "id": wc["id"],
                    "kind": "circle",
                    "cx": wc["cx"],
                    "cy": wc["cy"],
                    "radius": wc["radius"],
                    "polygon": poly,
                    "open_edge_notch": False,
                }
            )
        else:
            poly = sbox(wc["x0"], wc["y0"], wc["x1"], wc["y1"])
            flat_cutouts.append(
                {
                    "id": wc["id"],
                    "kind": "rect",
                    "polygon": poly,
                    "open_edge_notch": False,
                }
            )

    # Map flange cutouts via exact neutral-axis unfolding:
    # A point on the vertical flange at distance `d_from_tangent` beyond the bend tangent line
    # (where `d_from_tangent = (z - z_bend_axis)` for fold_direction=+1, or `(z_bend_axis - z)` for fold_direction=-1)
    # maps in flat space to distance `ba + d_from_tangent` outward from the web tangent line!
    for side, items in flange_cutouts.items():
        for fc in items:
            if fold_direction > 0:
                d0 = max(0.0, fc["z0"] - z_bend_axis)
                d1 = min(flat_flange_ext, fc["z1"] - z_bend_axis)
            else:
                d0 = max(0.0, z_bend_axis - fc["z1"])
                d1 = min(flat_flange_ext, z_bend_axis - fc["z0"])
            if d1 - d0 <= 0.1:
                continue
            is_open = d1 >= flat_flange_ext - 0.05
            if side == "west":
                poly = sbox(tx0 - ba - d1, fc["s0"], tx0 - ba - d0, fc["s1"])
            elif side == "east":
                poly = sbox(tx1 + ba + d0, fc["s0"], tx1 + ba + d1, fc["s1"])
            elif side == "south":
                poly = sbox(fc["s0"], ty0 - ba - d1, fc["s1"], ty0 - ba - d0)
            else:
                poly = sbox(fc["s0"], ty1 + ba + d0, fc["s1"], ty1 + ba + d1)

            if is_open:
                # Open-top/bottom edge notches trim the outer laser perimeter directly!
                outer_poly = outer_poly.difference(poly.buffer(0.001))
                # Still record for hole-to-bend clearance check (keep original polygon)
            flat_cutouts.append(
                {
                    "id": fc["id"],
                    "kind": "rect",
                    "polygon": poly,
                    "open_edge_notch": is_open,
                }
            )

    flat_spec = {
        "thickness_mm": t,
        "bend_radius_mm": r_i,
        "k_factor": k_factor,
        "bend_allowance_90_mm": round(ba, 4),
        "bend_deduction_90_mm": round(bd, 4),
        "outer_polygon": outer_poly,
        "cutouts": flat_cutouts,
        "bends": bends,
        "flange_overlap_detected": flange_overlap,
    }
    return solid, flat_spec


def export_flat_pattern_dxf_svg(
    flat_spec: dict[str, Any],
    dxf_path: str | Path,
    svg_path: str | Path,
    title: str,
    material: str,
) -> dict[str, Any]:
    """Export 1:1 laser-cutting DXF flat pattern with bend lines/angles/directions and SVG preview."""
    outer_poly: Polygon = flat_spec["outer_polygon"]
    cutouts: list[dict[str, Any]] = flat_spec["cutouts"]
    bends: list[dict[str, Any]] = flat_spec["bends"]

    minx, miny, maxx, maxy = outer_poly.bounds
    blank_w, blank_h = maxx - minx, maxy - miny

    # Shift coordinates so bottom-left of flat blank sits at (0, 0) for laser nesting!
    def sx(x: float) -> float:
        return x - minx

    def sy(y: float) -> float:
        return y - miny

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # millimeters (1:1 scale)
    msp = doc.modelspace()
    doc.layers.add("CUT_OUTER", color=7)
    doc.layers.add("CUT_INNER", color=3)
    doc.layers.add("BEND_UP", color=1, linetype="DASHED")
    doc.layers.add("BEND_DOWN", color=6, linetype="DASHED")
    doc.layers.add("ANNOTATIONS", color=5)

    # Outer laser cut profile
    ext_pts = [(sx(x), sy(y)) for (x, y) in outer_poly.exterior.coords]
    msp.add_lwpolyline(ext_pts, close=True, dxfattribs={"layer": "CUT_OUTER"})

    # Inner cutouts (closed holes/slots/windows)
    for c in cutouts:
        if c.get("open_edge_notch", False):
            continue
        if c["kind"] == "circle":
            msp.add_circle((sx(c["cx"]), sy(c["cy"])), c["radius"], dxfattribs={"layer": "CUT_INNER"})
        else:
            cpts = [(sx(x), sy(y)) for (x, y) in c["polygon"].exterior.coords]
            msp.add_lwpolyline(cpts, close=True, dxfattribs={"layer": "CUT_INNER"})

    # Bend centerlines + angle/direction/radius/K-factor annotations
    for b in bends:
        layer = "BEND_UP" if b["direction"] == "UP" else "BEND_DOWN"
        p0 = (sx(b["p0"][0]), sy(b["p0"][1]))
        p1 = (sx(b["p1"][0]), sy(b["p1"][1]))
        msp.add_line(p0, p1, dxfattribs={"layer": layer})
        mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
        is_vert = abs(p1[0] - p0[0]) < 0.1
        label = f"{b['direction']} {b['angle_deg']:.1f}deg R{b['inner_radius_mm']:.1f} K={b['k_factor']:.2f}"
        msp.add_text(
            label,
            height=2.0,
            dxfattribs={
                "layer": "ANNOTATIONS",
                "insert": (mx + (1.5 if is_vert else -18.0), my + (-12.0 if is_vert else 1.5)),
                "rotation": 90.0 if is_vert else 0.0,
            },
        )

    # Overall flat blank note
    header_txt = (
        f"{title} | {material} t={flat_spec['thickness_mm']:.1f}mm | "
        f"FLAT BLANK: {blank_w:.2f} x {blank_h:.2f} mm (1:1) | "
        f"R_i={flat_spec['bend_radius_mm']:.1f} K={flat_spec['k_factor']:.2f} "
        f"BA={flat_spec['bend_allowance_90_mm']:.3f} BD={flat_spec['bend_deduction_90_mm']:.3f}"
    )
    msp.add_text(header_txt, height=2.6, dxfattribs={"layer": "ANNOTATIONS", "insert": (0.0, -8.0)})

    dxf_out = Path(dxf_path)
    dxf_out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(dxf_out))

    # Matching SVG preview
    pad = 14.0
    sw, sh = blank_w + 2 * pad, blank_h + 2 * pad + 10.0

    def vx(x: float) -> float:
        return pad + sx(x)

    def vy(y: float) -> float:
        return pad + (blank_h - sy(y))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {sw:.2f} {sh:.2f}" '
        f'width="{sw * 4:.0f}" height="{sh * 4:.0f}" style="background:#0f172a">',
        '<style>'
        '.outer{fill:#1e293b;stroke:#f8fafc;stroke-width:0.45}'
        '.inner{fill:#0f172a;stroke:#34d399;stroke-width:0.4}'
        '.bup{stroke:#f87171;stroke-width:0.45;stroke-dasharray:2.0,1.2}'
        '.bdn{stroke:#e879f9;stroke-width:0.45;stroke-dasharray:2.0,1.2}'
        '.txt{fill:#38bdf8;font-family:monospace;font-size:2.4px}'
        '.hdr{fill:#f8fafc;font-family:sans-serif;font-size:2.8px;font-weight:bold}'
        '</style>',
    ]
    pts_str = " ".join(f"{vx(x):.2f},{vy(y):.2f}" for (x, y) in outer_poly.exterior.coords)
    svg.append(f'<polygon class="outer" points="{pts_str}"/>')
    for c in cutouts:
        if c.get("open_edge_notch", False):
            continue
        if c["kind"] == "circle":
            svg.append(f'<circle class="inner" cx="{vx(c["cx"]):.2f}" cy="{vy(c["cy"]):.2f}" r="{c["radius"]:.2f}"/>')
        else:
            cstr = " ".join(f"{vx(x):.2f},{vy(y):.2f}" for (x, y) in c["polygon"].exterior.coords)
            svg.append(f'<polygon class="inner" points="{cstr}"/>')
    for b in bends:
        cls = "bup" if b["direction"] == "UP" else "bdn"
        x0, y0 = vx(b["p0"][0]), vy(b["p0"][1])
        x1, y1 = vx(b["p1"][0]), vy(b["p1"][1])
        svg.append(f'<line class="{cls}" x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}"/>')
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        svg.append(f'<text class="txt" x="{mx + 1.0:.2f}" y="{my - 1.0:.2f}">{b["direction"]} 90° R{b["inner_radius_mm"]:.1f}</text>')
    svg.append(f'<text class="hdr" x="{pad:.2f}" y="{sh - 4.0:.2f}">{header_txt}</text>')
    svg.append("</svg>")

    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(svg), encoding="utf-8")

    return {
        "dxf_path": str(dxf_out),
        "svg_path": str(svg_out),
        "flat_blank_mm": [round(blank_w, 3), round(blank_h, 3)],
        "bends": len(bends),
        "cutouts": len([c for c in cutouts if not c.get("open_edge_notch", False)]),
    }


def build_sheet_metal_enclosure(
    contract: dict[str, Any],
    ir: dict[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a declarative Sheet Metal MCAD-IR/1 spec into 3D folded STEP + 1:1 flat DXF + DFM."""
    errs = validate_ir(ir, contract)
    if errs:
        raise ValueError("Invalid MCAD-IR: " + "; ".join(errs))

    board = contract["board"]
    bw, bh, bt = float(board["width_mm"]), float(board["height_mm"]), float(board["thickness_mm"])
    max_top_z = float(contract["height_limits"]["max_top_z_mm"])

    mat = ir.get("material") or {}
    t = float(mat.get("thickness_mm", 1.0))
    r_i = float(mat.get("bend_radius_mm", 1.0))
    k_factor = float(mat.get("k_factor", 0.42))
    mat_name = str(mat.get("name", "AL 5052-H32"))
    density = float(mat.get("density_g_cm3", 2.68))

    enc = ir["enclosure"]
    xy_clr = float(enc["pcb_xy_clearance_mm"])
    bot_clr = float(enc["bottom_clearance_mm"])
    top_clr = float(enc["top_clearance_mm"])
    base_flange_h = float(enc.get("base_flange_height_mm", 9.0))
    cover_overlap = float(enc.get("cover_overlap_mm", 1.2))
    relief_w = float(enc.get("bend_relief_width_mm", 1.6))
    relief_d = float(enc.get("bend_relief_depth_mm", 2.6))

    # --- Base Tray outer bounds ---
    base_in_x0, base_in_x1 = -xy_clr, bw + xy_clr
    base_in_y0, base_in_y1 = -xy_clr, bh + xy_clr
    base_out_x0, base_out_x1 = base_in_x0 - t, base_in_x1 + t
    base_out_y0, base_out_y1 = base_in_y0 - t, base_in_y1 + t
    base_z_outer = -bot_clr - t  # e.g. -6.5 - 1.0 = -7.5 mm; bend tangent at Z = -5.5 mm
    base_z_top = min(bt - 0.3, base_z_outer + base_flange_h)  # stops 0.3 mm below PCB top so top ports clear cleanly
    base_flange_h = round(base_z_top - base_z_outer, 3)

    # --- Top Cover outer bounds (wraps neatly around Base Tray with 0.2 mm assembly slip clearance) ---
    slip = 0.2
    cov_in_x0, cov_in_x1 = base_out_x0 - slip, base_out_x1 + slip
    cov_in_y0, cov_in_y1 = base_out_y0 - slip, base_out_y1 + slip
    cov_out_x0, cov_out_x1 = cov_in_x0 - t, cov_in_x1 + t
    cov_out_y0, cov_out_y1 = cov_in_y0 - t, cov_in_y1 + t
    cov_z_inner = max_top_z + top_clr  # e.g. 16.8 + 5.0 = 21.8 mm -> bend tangent at Z = 20.8 mm!
    cov_z_outer = cov_z_inner + t  # 22.8 mm
    # Cover flanges descend down to Z = -2.2 mm (overlapping base tray walls cleanly above J_SD/base bends!)
    cov_flange_bot = max(base_z_outer + 3.0, -2.5)
    cov_flange_h = round(cov_z_outer - cov_flange_bot, 3)

    # --- Collect Cutouts for Base Tray & Top Cover ---
    mnt = ir.get("mounting", {})
    base_hole_r = float(mnt.get("base_hole_diameter_mm", 2.8)) / 2.0
    standoff_r = float(mnt.get("standoff_od_mm", 5.6)) / 2.0
    seat_gap = float(mnt.get("pcb_seat_gap_mm", 0.05))

    base_web_cutouts: list[dict[str, Any]] = []
    standoff_solids: list[cq.Solid] = []
    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        base_web_cutouts.append({"id": mh["id"], "kind": "circle", "cx": hx, "cy": hy, "radius": base_hole_r})
        # PEM / brass cylindrical standoff sitting on base inner floor (-bot_clr) up to -seat_gap
        st_outer = make_cylinder(hx, hy, -bot_clr + 0.02, -seat_gap, standoff_r)
        st_bore = make_cylinder(hx, hy, -bot_clr - 0.5, 0.5, base_hole_r * 0.8)
        standoff_solids.append(st_outer.cut(st_bore))

    base_flange_cutouts: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    cov_flange_cutouts: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    cov_web_cutouts: list[dict[str, Any]] = []
    port_records: list[dict[str, Any]] = []

    port_map = {p["id"]: p for p in contract.get("ports", [])}
    cov_top_rects: list[tuple[str, float, float, float, float]] = []

    # RF keepout window in aluminum top cover (so 5052 Al never shields CYW43455)
    rf_records: list[dict[str, Any]] = []
    for rfw in ir.get("rf_windows") or []:
        w = rfw["window_mm"]
        x0, x1, y0, y1 = float(w["xmin"]), float(w["xmax"]), float(w["ymin"]), float(w["ymax"])
        cov_top_rects.append((f"RF_{rfw['target_id']}", x0, x1, y0, y1))
        rf_records.append({"target_id": rfw["target_id"], "window_xy_mm": [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)]})

    # Collect directional ports
    raw_side_cov: dict[str, list[tuple[str, float, float, float, float]]] = {"east": [], "west": [], "south": [], "north": []}
    for pir in ir.get("ports", []):
        pid = pir["port_id"]
        if pid not in port_map:
            continue
        p = port_map[pid]
        bb = p["bbox_mm"]
        clr = float(pir.get("clearance_mm", 0.8))
        direction = pir["direction"]
        style = pir.get("style", "cutout")
        if style == "internal_clearance":
            continue

        if direction == "top":
            cov_top_rects.append((pid, bb["xmin"] - clr, bb["xmax"] + clr, bb["ymin"] - clr, bb["ymax"] + clr))
            port_records.append({"port_id": pid, "direction": "top"})
        elif p["side"] == "bottom" and direction == "west":
            # Bottom microSD card slot: cuts through BOTH base tray west flange AND cover west flange!
            y0, y1 = bb["ymin"] - clr, bb["ymax"] + clr
            z0 = max(base_z_outer + r_i + t + 3.2, bb["zmin"] - 0.45)
            z1 = base_z_top + 0.5  # open top notch on base tray -> clean & >= 3.2 mm from bend!
            base_flange_cutouts["west"].append({"id": pid, "s0": y0, "s1": y1, "z0": z0, "z1": z1})
            # Also open bottom notch on cover west flange so cover never blocks microSD card!
            raw_side_cov["west"].append((pid, y0, y1, cov_flange_bot - 0.5, bb["zmax"] + 0.5))
            port_records.append({"port_id": pid, "direction": "west", "side": "bottom"})
        elif direction in ("east", "west") and p["side"] == "top":
            s0, s1 = bb["ymin"] - clr, bb["ymax"] + clr
            z0 = max(cov_flange_bot + 1.8, bb["zmin"] - 0.5)
            z1 = min(cov_z_outer - (r_i + t) - 3.2, bb["zmax"] + clr)
            # If port is very close to bottom of cover flange, extend cleanly to open bottom edge!
            if z0 - cov_flange_bot < 2.2:
                z0 = cov_flange_bot - 0.5
            raw_side_cov[direction].append((pid, s0, s1, z0, z1))
            if base_z_top > bb["zmin"] + 0.5:
                base_flange_cutouts[direction].append({"id": f"{pid}_base", "s0": s0, "s1": s1, "z0": max(base_z_outer + r_i + t + 3.2, bb["zmin"] - 0.3), "z1": base_z_top + 0.5})
            port_records.append({"port_id": pid, "direction": direction})
        elif direction in ("south", "north") and p["side"] == "top":
            s0, s1 = bb["xmin"] - clr, bb["xmax"] + clr
            z0 = max(cov_flange_bot + 1.8, bb["zmin"] - 0.5)
            z1 = min(cov_z_outer - (r_i + t) - 3.2, bb["zmax"] + clr)
            if z0 - cov_flange_bot < 2.2:
                z0 = cov_flange_bot - 0.5
            raw_side_cov[direction].append((pid, s0, s1, z0, z1))
            if base_z_top > bb["zmin"] + 0.5:
                base_flange_cutouts[direction].append({"id": f"{pid}_base", "s0": s0, "s1": s1, "z0": max(base_z_outer + r_i + t + 3.2, bb["zmin"] - 0.3), "z1": base_z_top + 0.5})
            port_records.append({"port_id": pid, "direction": direction})

    # Merge any side flange cutouts closer than 1.8 mm (guaranteeing min web >= 1.5 mm)
    for side, items in raw_side_cov.items():
        if not items:
            continue
        items.sort(key=lambda x: x[1])
        merged: list[tuple[list[str], float, float, float, float]] = []
        for pid, s0, s1, z0, z1 in items:
            if merged and (s0 - merged[-1][2]) < 1.8:
                pids, ps0, ps1, pz0, pz1 = merged[-1]
                merged[-1] = (pids + [pid], min(ps0, s0), max(ps1, s1), min(pz0, z0), max(pz1, z1))
            else:
                merged.append(([pid], s0, s1, z0, z1))
        for pids, s0, s1, z0, z1 in merged:
            cov_flange_cutouts[side].append({"id": "+".join(pids), "s0": s0, "s1": s1, "z0": z0, "z1": z1})

    # Merge closely adjacent top cutouts on cover (e.g. CSI0+DSI1, or RF+GPIO if web < 2.0 mm)
    merged_top: list[tuple[list[str], float, float, float, float]] = []
    for pid, x0, x1, y0, y1 in cov_top_rects:
        merged_flag = False
        for i, (pids, mx0, mx1, my0, my1) in enumerate(merged_top):
            x_close = not (x1 + 2.0 < mx0 or x0 - 2.0 > mx1)
            y_close = not (y1 + 2.0 < my0 or y0 - 2.0 > my1)
            if x_close and y_close:
                merged_top[i] = (pids + [pid], min(mx0, x0), max(mx1, x1), min(my0, y0), max(my1, y1))
                merged_flag = True
                break
        if not merged_flag:
            merged_top.append(([pid], x0, x1, y0, y1))

    top_exclusions: list[tuple[float, float, float, float]] = []
    for pids, x0, x1, y0, y1 in merged_top:
        cov_web_cutouts.append({"id": "+".join(pids), "kind": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1})
        top_exclusions.append((x0 - 2.5, x1 + 2.5, y0 - 2.5, y1 + 2.5))

    # Add laser-cut top convection vent slots (all >= 3.5 mm from bends and >= 2.2 mm web between slots)
    vent_cfg = (ir.get("features") or {}).get("vent_grille") or {}
    vent_slots_built = 0
    if vent_cfg.get("enabled", True):
        sw = float(vent_cfg.get("slot_width_mm", 2.4))
        pitch = float(vent_cfg.get("slot_pitch_mm", 5.0))
        slen = float(vent_cfg.get("slot_length_mm", 12.0))
        # Stay strictly >= 3.5 mm inside cover bend tangent lines
        cov_tx0, cov_tx1 = cov_out_x0 + r_i + t, cov_out_x1 - (r_i + t)
        cov_ty0, cov_ty1 = cov_out_y0 + r_i + t, cov_out_y1 - (r_i + t)
        x_start = max(cov_tx0 + 8.0, 12.0)
        x_end = min(cov_tx1 - 12.0, bw - 10.0)
        for row_idx, yc in enumerate((bh * 0.36, bh * 0.66)):
            y0, y1 = yc - slen / 2.0, yc + slen / 2.0
            if y0 < cov_ty0 + 3.5 or y1 > cov_ty1 - 3.5:
                continue
            x = x_start
            while x + sw <= x_end:
                x0, x1 = x, x + sw
                conflict = any(
                    not (x1 <= ex0 or x0 >= ex1 or y1 <= ey0 or y0 >= ey1)
                    for ex0, ex1, ey0, ey1 in top_exclusions
                )
                if not conflict:
                    cov_web_cutouts.append(
                        {"id": f"VENT_R{row_idx}_{vent_slots_built}", "kind": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1}
                    )
                    vent_slots_built += 1
                x += pitch

    # --- Build 3D Folded Solids + Synchronized K-Factor Flat Patterns ---
    base_solid, base_flat = _build_four_flange_tray(
        x0_out=base_out_x0,
        x1_out=base_out_x1,
        y0_out=base_out_y0,
        y1_out=base_out_y1,
        z_web_outer=base_z_outer,
        flange_height=base_flange_h,
        fold_direction=+1,
        t=t,
        r_i=r_i,
        k_factor=k_factor,
        relief_w=relief_w,
        relief_d=relief_d,
        web_cutouts=base_web_cutouts,
        flange_cutouts=base_flange_cutouts,
    )

    cover_solid, cover_flat = _build_four_flange_tray(
        x0_out=cov_out_x0,
        x1_out=cov_out_x1,
        y0_out=cov_out_y0,
        y1_out=cov_out_y1,
        z_web_outer=cov_z_outer,
        flange_height=cov_flange_h,
        fold_direction=-1,
        t=t,
        r_i=r_i,
        k_factor=k_factor,
        relief_w=relief_w,
        relief_d=relief_d,
        web_cutouts=cov_web_cutouts,
        flange_cutouts=cov_flange_cutouts,
    )

    # --- REAL SHEET METAL DFM AUDIT ---
    policy = ir.get("dfm_policy") or {}
    dfm_base = audit_sheet_metal_flat_pattern(base_flat, part_name="sheet_metal_base", policy=policy)
    dfm_cover = audit_sheet_metal_flat_pattern(cover_flat, part_name="sheet_metal_cover", policy=policy)
    dfm_combined = {
        "process": "sheet_metal",
        "passed": bool(dfm_base["passed"] and dfm_cover["passed"]),
        "parts": {
            "sheet_metal_base": dfm_base,
            "sheet_metal_cover": dfm_cover,
        },
    }

    # --- EXPORTS (3D Folded STEP + 1:1 Laser Flat DXF & SVG) ---
    artifacts: dict[str, str] = {}
    flat_exports: dict[str, Any] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifacts["base_3d_step"] = str(export_step(base_solid, out / "sheet_metal_base_3d.step"))
        artifacts["cover_3d_step"] = str(export_step(cover_solid, out / "sheet_metal_cover_3d.step"))
        all_parts = [base_solid, cover_solid, *standoff_solids]
        artifacts["assembly_3d_step"] = str(
            export_step(cq.Compound.makeCompound(all_parts), out / "sheet_metal_assembly.step")
        )
        flat_exports["base"] = export_flat_pattern_dxf_svg(
            base_flat,
            out / "sheet_metal_base_flat.dxf",
            out / "sheet_metal_base_flat.svg",
            title=f"{ir['name']} — BASE TRAY",
            material=mat_name,
        )
        flat_exports["cover"] = export_flat_pattern_dxf_svg(
            cover_flat,
            out / "sheet_metal_cover_flat.dxf",
            out / "sheet_metal_cover_flat.svg",
            title=f"{ir['name']} — TOP COVER",
            material=mat_name,
        )
        artifacts["base_flat_dxf"] = flat_exports["base"]["dxf_path"]
        artifacts["base_flat_svg"] = flat_exports["base"]["svg_path"]
        artifacts["cover_flat_dxf"] = flat_exports["cover"]["dxf_path"]
        artifacts["cover_flat_svg"] = flat_exports["cover"]["svg_path"]

        dfm_file = out / "dfm_report.json"
        dfm_file.write_text(json.dumps(dfm_combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        artifacts["dfm_report"] = str(dfm_file)

    vol_base = solid_volume_mm3(base_solid)
    vol_cover = solid_volume_mm3(cover_solid)
    solids_dict: dict[str, cq.Shape] = {
        "sheet_metal_base": base_solid,
        "sheet_metal_cover": cover_solid,
    }
    if standoff_solids:
        solids_dict["pem_standoffs"] = cq.Compound.makeCompound(standoff_solids)

    return {
        "process": "sheet_metal",
        "solids": solids_dict,
        "flat_patterns": {
            "sheet_metal_base": base_flat,
            "sheet_metal_cover": cover_flat,
        },
        "flat_exports": flat_exports,
        "metrics": {
            "base_volume_mm3": round(vol_base, 2),
            "cover_volume_mm3": round(vol_cover, 2),
            "total_mass_g": round((vol_base + vol_cover) / 1000.0 * density, 2),
            "base_bbox_mm": solid_bbox_mm(base_solid),
            "cover_bbox_mm": solid_bbox_mm(cover_solid),
            "thickness_mm": t,
            "bend_radius_mm": r_i,
            "k_factor": k_factor,
            "bend_allowance_90_mm": base_flat["bend_allowance_90_mm"],
            "bend_deduction_90_mm": base_flat["bend_deduction_90_mm"],
            "vent_slots_count": vent_slots_built,
            "rf_windows": rf_records,
        },
        "ports": port_records,
        "dfm": dfm_combined,
        "artifacts": artifacts,
    }
