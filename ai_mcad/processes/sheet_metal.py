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
from ..drawing_2d import export_engineering_drawing
from ..geometry import (
    export_step,
    make_box,
    make_cylinder,
    make_port_profile_polygon_2d,
    make_port_profile_solid,
    plan_flush_bezel_groups,
    solid_bbox_mm,
    solid_volume_mm3,
)
from ..hardware import (
    DENSITY_BRASS_G_CM3,
    DENSITY_RUBBER_FOOT_G_CM3,
    DENSITY_SS304_G_CM3,
    build_rubber_feet,
    compute_shape_mass_g,
    export_named_assembly_step,
    make_pem_standoff,
    make_socket_button_screw,
    select_fastener_spec,
    write_mechanical_bom,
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
    inset_tabs: dict[str, list[dict[str, Any]]] | None = None,
    flange_interrupts: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[cq.Solid, dict[str, Any]]:
    """Build BOTH an exact 3D B-Rep folded 4-flange tray AND its synchronized 1:1 K-Factor flat pattern!

    Supports optional local inset bend tabs (`inset_tabs`) per side so recessed I/O port groups
    can sit flush with a single 1.0 mm sheet bezel while preserving SM-03 hole-to-bend clearance
    everywhere else on the tray.
    """
    ossb = r_i + t
    ba = bend_allowance_mm(90.0, r_i, t, k_factor)
    bd = bend_deduction_mm(90.0, r_i, t, k_factor)
    flat_flange_ext = flange_height - ossb
    if flat_flange_ext <= 0.1:
        raise ValueError(f"Flange height {flange_height} too small for OSSB {ossb}")

    tx0, tx1 = x0_out + ossb, x1_out - ossb
    ty0, ty1 = y0_out + ossb, y1_out - ossb
    fx_lo, fx_hi = tx0 + 0.2, tx1 - 0.2
    fy_lo, fy_hi = ty0 + 0.2, ty1 - 0.2
    tab_gap = max(1.6, relief_w)

    # Plan flange segments per side (main-plane segments interleaved with any inset bezel tabs)
    side_specs = {
        "west": ("Y", -1, x0_out, tx0, fy_lo, fy_hi),
        "east": ("Y", +1, x1_out, tx1, fy_lo, fy_hi),
        "south": ("X", -1, y0_out, ty0, fx_lo, fx_hi),
        "north": ("X", +1, y1_out, ty1, fx_lo, fx_hi),
    }
    tabs_map = inset_tabs or {}
    interrupts_map = flange_interrupts or {}
    segments_by_side: dict[str, list[dict[str, Any]]] = {}
    web_notches_2d: list[Polygon] = []
    web_notches_3d: list[tuple[float, float, float, float]] = []

    for side, (axis, sign, main_out, main_t, span_lo, span_hi) in side_specs.items():
        stabs = sorted(tabs_map.get(side) or [], key=lambda d: float(d["s0"]))
        sints = sorted(interrupts_map.get(side) or [], key=lambda d: float(d["gap_s0"]))
        segs: list[dict[str, Any]] = []
        if not stabs and not sints:
            segs.append(
                {
                    "id": f"BEND_{side.upper()}",
                    "axis": axis,
                    "sign": sign,
                    "out_coord": main_out,
                    "tangent_coord": main_t,
                    "s0": span_lo,
                    "s1": span_hi,
                    "is_tab": False,
                }
            )
        else:
            # Unified sorted event stream supporting inset bezel tabs AND open-end L-bay flange interrupts
            # simultaneously on the same wall (e.g. inset USB-C bezel + L-bay screw terminal on one edge).
            events: list[tuple[float, str, dict[str, Any]]] = []
            for tb in stabs:
                events.append((max(span_lo, float(tb["s0"])), "tab", tb))
            for intr in sints:
                events.append((max(span_lo, float(intr["gap_s0"])), "interrupt", intr))
            events.sort(key=lambda e: e[0])

            cur = span_lo
            main_idx = 0
            tab_idx = 0
            for _ev_s, ev_kind, ev in events:
                if ev_kind == "interrupt":
                    g0 = max(span_lo, float(ev["gap_s0"]))
                    g1 = min(span_hi, float(ev["gap_s1"]))
                    if g0 - cur >= 5.0:
                        segs.append(
                            {
                                "id": f"BEND_{side.upper()}_{main_idx}",
                                "axis": axis,
                                "sign": sign,
                                "out_coord": main_out,
                                "tangent_coord": main_t,
                                "s0": cur,
                                "s1": g0,
                                "is_tab": False,
                            }
                        )
                        main_idx += 1
                    ns0 = max(g0, float(ev["notch_s0"]))
                    ns1 = min(g1, float(ev["notch_s1"]))
                    in_coord = float(ev["notch_in_coord"])
                    if side == "west" and in_coord > main_t:
                        web_notches_2d.append(sbox(main_t - 0.1, ns0, in_coord, ns1))
                        web_notches_3d.append((main_t - 0.5, in_coord, ns0, ns1))
                    elif side == "east" and in_coord < main_t:
                        web_notches_2d.append(sbox(in_coord, ns0, main_t + 0.1, ns1))
                        web_notches_3d.append((in_coord, main_t + 0.5, ns0, ns1))
                    elif side == "south" and in_coord > main_t:
                        web_notches_2d.append(sbox(ns0, main_t - 0.1, ns1, in_coord))
                        web_notches_3d.append((ns0, ns1, main_t - 0.5, in_coord))
                    elif side == "north" and in_coord < main_t:
                        web_notches_2d.append(sbox(ns0, in_coord, ns1, main_t + 0.1))
                        web_notches_3d.append((ns0, ns1, in_coord, main_t + 0.5))
                    cur = max(cur, g1)
                else:
                    t_s0 = max(span_lo, float(ev["s0"]))
                    t_s1 = min(span_hi, float(ev["s1"]))
                    t_out = float(ev["out_coord"])
                    t_tan = t_out - sign * ossb
                    left_end = t_s0 - tab_gap
                    if left_end - cur >= 5.0:
                        segs.append(
                            {
                                "id": f"BEND_{side.upper()}_{main_idx}",
                                "axis": axis,
                                "sign": sign,
                                "out_coord": main_out,
                                "tangent_coord": main_t,
                                "s0": cur,
                                "s1": left_end,
                                "is_tab": False,
                            }
                        )
                        main_idx += 1
                    segs.append(
                        {
                            "id": f"BEND_{side.upper()}_TAB_{tab_idx}",
                            "axis": axis,
                            "sign": sign,
                            "out_coord": t_out,
                            "tangent_coord": t_tan,
                            "s0": t_s0,
                            "s1": t_s1,
                            "is_tab": True,
                        }
                    )
                    tab_idx += 1
                    # Carve laser relief notch back from main tangent to inset tab tangent
                    n_s0 = max(ty0 if axis == "Y" else tx0, t_s0 - tab_gap)
                    n_s1 = min(ty1 if axis == "Y" else tx1, t_s1 + tab_gap)
                    if side == "west":
                        xlo_n, xhi_n = main_t - 0.1, t_tan
                        web_notches_2d.append(sbox(xlo_n, n_s0, xhi_n, n_s1))
                        web_notches_3d.append((xlo_n, xhi_n, n_s0, n_s1))
                    elif side == "east":
                        xlo_n, xhi_n = t_tan, main_t + 0.1
                        web_notches_2d.append(sbox(xlo_n, n_s0, xhi_n, n_s1))
                        web_notches_3d.append((xlo_n, xhi_n, n_s0, n_s1))
                    elif side == "south":
                        ylo_n, yhi_n = main_t - 0.1, t_tan
                        web_notches_2d.append(sbox(n_s0, ylo_n, n_s1, yhi_n))
                        web_notches_3d.append((n_s0, n_s1, ylo_n, yhi_n))
                    else:
                        ylo_n, yhi_n = t_tan, main_t + 0.1
                        web_notches_2d.append(sbox(n_s0, ylo_n, n_s1, yhi_n))
                        web_notches_3d.append((n_s0, n_s1, ylo_n, yhi_n))
                    cur = max(cur, t_s1 + tab_gap)

            if span_hi - cur >= 5.0:
                segs.append(
                    {
                        "id": f"BEND_{side.upper()}_{main_idx}",
                        "axis": axis,
                        "sign": sign,
                        "out_coord": main_out,
                        "tangent_coord": main_t,
                        "s0": cur,
                        "s1": span_hi,
                        "is_tab": False,
                    }
                )
        segments_by_side[side] = segs

    # --- 1. 3D OPEN-CASCADE FOLDED B-REP ---
    if fold_direction > 0:
        z_web_lo, z_web_hi = z_web_outer, z_web_outer + t
        z_bend_axis = z_web_outer + ossb
        z_flange_lo, z_flange_hi = z_bend_axis, z_web_outer + flange_height
        q_z = -1
    else:
        z_web_lo, z_web_hi = z_web_outer - t, z_web_outer
        z_bend_axis = z_web_outer - ossb
        z_flange_lo, z_flange_hi = z_web_outer - flange_height, z_bend_axis
        q_z = +1

    solid = make_box(tx0, tx1, ty0, ty1, z_web_lo, z_web_hi)
    for nx0, nx1, ny0, ny1 in web_notches_3d:
        solid = solid.cut(make_box(nx0, nx1, ny0, ny1, z_web_lo - 0.5, z_web_hi + 0.5))

    for side, segs in segments_by_side.items():
        for seg in segs:
            ax, sgn = seg["axis"], seg["sign"]
            out_c, tan_c = seg["out_coord"], seg["tangent_coord"]
            s0, s1 = seg["s0"], seg["s1"]
            if ax == "Y":
                b_arc = _make_90deg_bend_arc_solid("Y", (tan_c, 0.0, z_bend_axis), s0, s1, r_i, t, sgn, q_z)
                fx0_s, fx1_s = (out_c, out_c + t) if sgn < 0 else (out_c - t, out_c)
                f_wall = make_box(fx0_s, fx1_s, s0, s1, z_flange_lo, z_flange_hi)
            else:
                b_arc = _make_90deg_bend_arc_solid("X", (0.0, tan_c, z_bend_axis), s0, s1, r_i, t, sgn, q_z)
                fy0_s, fy1_s = (out_c, out_c + t) if sgn < 0 else (out_c - t, out_c)
                f_wall = make_box(s0, s1, fy0_s, fy1_s, z_flange_lo, z_flange_hi)
            solid = solid.fuse(b_arc).fuse(f_wall)

    # Cut web holes/slots in 3D
    for wc in web_cutouts:
        if wc["kind"] == "circle":
            cyl = make_cylinder(wc["cx"], wc["cy"], z_web_lo - 1.0, z_web_hi + 1.0, wc["radius"])
            solid = solid.cut(cyl)
        else:
            box_c = make_box(wc["x0"], wc["x1"], wc["y0"], wc["y1"], z_web_lo - 1.0, z_web_hi + 1.0)
            solid = solid.cut(box_c)

    # Cut flange cutouts in 3D against their owning flange segment plane
    def _find_owner_seg(side: str, fc_s0: float, fc_s1: float) -> dict[str, Any] | None:
        mid = 0.5 * (fc_s0 + fc_s1)
        for seg in segments_by_side[side]:
            if seg["s0"] - 0.5 <= mid <= seg["s1"] + 0.5:
                return seg
        return None

    cutout_owners: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for side, items in flange_cutouts.items():
        for fc in items:
            owner = _find_owner_seg(side, fc["s0"], fc["s1"])
            if owner is None:
                continue
            out_c = owner["out_coord"]
            sgn = owner["sign"]
            if fc.get("poly_sz"):
                w_lo, w_hi = (out_c - 1.0, out_c + t + 1.0) if sgn < 0 else (out_c - t - 1.0, out_c + 1.0)
                c3 = make_port_profile_solid(side, w_lo, w_hi, fc["poly_sz"])
                solid = solid.cut(c3)
            else:
                rects = fc.get("rects") or [(fc["s0"], fc["s1"], fc["z0"], fc["z1"])]
                for rs0, rs1, z0, z1 in rects:
                    if side in ("west", "east"):
                        x_lo_c, x_hi_c = (out_c - 1.0, out_c + t + 1.0) if sgn < 0 else (out_c - t - 1.0, out_c + 1.0)
                        c3 = make_box(x_lo_c, x_hi_c, rs0, rs1, z0, z1)
                    else:
                        y_lo_c, y_hi_c = (out_c - 1.0, out_c + t + 1.0) if sgn < 0 else (out_c - t - 1.0, out_c + 1.0)
                        c3 = make_box(rs0, rs1, y_lo_c, y_hi_c, z0, z1)
                    solid = solid.cut(c3)
            cutout_owners.append((side, fc, owner))

    # --- 2. EXACT SYNCHRONIZED 1:1 K-FACTOR FLAT PATTERN (2D SHAPELY) ---
    p_web = sbox(tx0, ty0, tx1, ty1)
    for n2d in web_notches_2d:
        p_web = p_web.difference(n2d)

    flange_polys: list[Polygon] = []
    bends: list[dict[str, Any]] = []
    bend_dir_label = "UP" if fold_direction > 0 else "DOWN"

    for side, segs in segments_by_side.items():
        for seg in segs:
            ax, sgn = seg["axis"], seg["sign"]
            tan_c, s0, s1 = seg["tangent_coord"], seg["s0"], seg["s1"]
            if ax == "Y":
                if sgn < 0:
                    fp = sbox(tan_c - ba - flat_flange_ext, s0, tan_c, s1)
                    bz = sbox(tan_c - ba, s0, tan_c, s1)
                    p0, p1 = [round(tan_c - ba / 2.0, 4), round(s0, 4)], [round(tan_c - ba / 2.0, 4), round(s1, 4)]
                else:
                    fp = sbox(tan_c, s0, tan_c + ba + flat_flange_ext, s1)
                    bz = sbox(tan_c, s0, tan_c + ba, s1)
                    p0, p1 = [round(tan_c + ba / 2.0, 4), round(s0, 4)], [round(tan_c + ba / 2.0, 4), round(s1, 4)]
            else:
                if sgn < 0:
                    fp = sbox(s0, tan_c - ba - flat_flange_ext, s1, tan_c)
                    bz = sbox(s0, tan_c - ba, s1, tan_c)
                    p0, p1 = [round(s0, 4), round(tan_c - ba / 2.0, 4)], [round(s1, 4), round(tan_c - ba / 2.0, 4)]
                else:
                    fp = sbox(s0, tan_c, s1, tan_c + ba + flat_flange_ext)
                    bz = sbox(s0, tan_c, s1, tan_c + ba)
                    p0, p1 = [round(s0, 4), round(tan_c + ba / 2.0, 4)], [round(s1, 4), round(tan_c + ba / 2.0, 4)]
            flange_polys.append(fp)
            bends.append(
                {
                    "id": seg["id"],
                    "p0": p0,
                    "p1": p1,
                    "angle_deg": 90.0,
                    "direction": bend_dir_label,
                    "inner_radius_mm": r_i,
                    "k_factor": k_factor,
                    "bend_allowance_mm": round(ba, 4),
                    "flange_length_mm": round(flange_height, 3),
                    "bend_zone_polygon": bz,
                    "has_relief": True,
                    "relief_width_mm": round(max(relief_w, ba + 0.2), 3),
                    "relief_depth_mm": round(max(relief_d, ba), 3),
                }
            )

    flange_overlap = False
    for i in range(len(flange_polys)):
        for j in range(i + 1, len(flange_polys)):
            if flange_polys[i].intersection(flange_polys[j]).area > 1e-4:
                flange_overlap = True

    outer_poly = unary_union([p_web, *flange_polys])
    r_extra = max(0.0, relief_d - ba)
    if r_extra > 0.01:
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
        for b in bends:
            b["relief_depth_mm"] = round(max(relief_d, ba + r_extra), 3)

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
            flat_cutouts.append(
                {
                    "id": wc["id"],
                    "kind": "rect",
                    "polygon": sbox(wc["x0"], wc["y0"], wc["x1"], wc["y1"]),
                    "open_edge_notch": False,
                }
            )

    for side, fc, owner in cutout_owners:
        tan_c = owner["tangent_coord"]
        if fc.get("poly_sz"):
            pts_2d: list[tuple[float, float]] = []
            is_open = False
            for s_v, z_v in fc["poly_sz"]:
                d_raw = (z_v - z_bend_axis) if fold_direction > 0 else (z_bend_axis - z_v)
                if d_raw >= flat_flange_ext - 0.05:
                    is_open = True
                d_clamped = max(0.0, min(flat_flange_ext, d_raw))
                if side == "west":
                    pts_2d.append((tan_c - ba - d_clamped, float(s_v)))
                elif side == "east":
                    pts_2d.append((tan_c + ba + d_clamped, float(s_v)))
                elif side == "south":
                    pts_2d.append((float(s_v), tan_c - ba - d_clamped))
                else:
                    pts_2d.append((float(s_v), tan_c + ba + d_clamped))
            poly = Polygon(pts_2d).buffer(0)
            if poly.is_empty or poly.area <= 1e-4:
                continue
            if is_open:
                outer_poly = outer_poly.difference(poly.buffer(0.001))
            flat_cutouts.append(
                {
                    "id": fc["id"],
                    "kind": "poly",
                    "shape": fc.get("shape", "poly"),
                    "polygon": poly,
                    "open_edge_notch": is_open,
                }
            )
            continue

        rects = fc.get("rects") or [(fc["s0"], fc["s1"], fc["z0"], fc["z1"])]
        sub_polys: list[Polygon] = []
        is_open = False
        for rs0, rs1, z0, z1 in rects:
            if fold_direction > 0:
                d0 = max(0.0, z0 - z_bend_axis)
                d1 = min(flat_flange_ext, z1 - z_bend_axis)
            else:
                d0 = max(0.0, z_bend_axis - z1)
                d1 = min(flat_flange_ext, z_bend_axis - z0)
            if d1 - d0 <= 0.1:
                continue
            if d1 >= flat_flange_ext - 0.05:
                is_open = True
            if side == "west":
                sub_polys.append(sbox(tan_c - ba - d1, rs0, tan_c - ba - d0, rs1))
            elif side == "east":
                sub_polys.append(sbox(tan_c + ba + d0, rs0, tan_c + ba + d1, rs1))
            elif side == "south":
                sub_polys.append(sbox(rs0, tan_c - ba - d1, rs1, tan_c - ba - d0))
            else:
                sub_polys.append(sbox(rs0, tan_c + ba + d0, rs1, tan_c + ba + d1))

        if not sub_polys:
            continue
        poly = sub_polys[0] if len(sub_polys) == 1 else unary_union(sub_polys).buffer(0)

        if is_open:
            outer_poly = outer_poly.difference(poly.buffer(0.001))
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
    bot_clr = float(enc["bottom_clearance_mm"])
    top_clr = float(enc["top_clearance_mm"])
    base_flange_h = float(enc.get("base_flange_height_mm", 9.0))
    relief_w = float(enc.get("bend_relief_width_mm", 1.6))
    relief_d = float(enc.get("bend_relief_depth_mm", 2.6))
    policy = ir.get("dfm_policy") or {}
    min_h2b = float(policy.get("min_hole_to_bend_mm", 2.0 * t + r_i))
    ossb = r_i + t

    # --- Base & Cover shared flush outer bounds (single 1.0 mm wall, SM-03 computed per side!) ---
    base_z_outer = -bot_clr - t
    # Seat the cover butt-seam at Z=0.00 mm (base top at -0.20 mm, flange >= 7.3 mm >= 5.0 mm SM-02)
    # so closed laser-cut top-side port holes at z_lo = bt + 0.02 = 1.62 mm preserve >= 1.62 mm >= 1.50 mm
    # SM-06 edge web while completely concealing the FR4 PCB substrate edge!
    base_z_top = min(-0.20, base_z_outer + base_flange_h)
    base_flange_h = round(base_z_top - base_z_outer, 3)

    cov_z_inner = max_top_z + top_clr
    cov_z_outer = cov_z_inner + t
    cov_flange_bot = round(base_z_top + 0.2, 3)  # flush butt-seam at Z=0.00 mm -> single 1.0 mm port panel!
    cov_flange_h = round(cov_z_outer - cov_flange_bot, 3)

    # --- Collect Cutouts for Base Tray & Top Cover ---
    mnt = ir.get("mounting", {})
    mholes = contract.get("mounting_holes") or []
    fspec = select_fastener_spec(mholes)
    base_hole_r = float(mnt.get("base_hole_diameter_mm", fspec["clearance_bore_mm"])) / 2.0
    standoff_r = float(mnt.get("standoff_od_mm", fspec["standoff_od_mm"])) / 2.0
    seat_gap = float(mnt.get("pcb_seat_gap_mm", 0.05))
    pem_bore_r = round(min(base_hole_r - 0.24, float(fspec["pilot_bore_mm"]) / 2.0 + 0.04), 4)

    base_web_cutouts: list[dict[str, Any]] = []
    lower_standoff_solids: list[cq.Solid] = []
    upper_standoff_solids: list[cq.Solid] = []
    for mh in mholes:
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        base_web_cutouts.append({"id": mh["id"], "kind": "circle", "cx": hx, "cy": hy, "radius": base_hole_r})
        lower_standoff_solids.append(make_pem_standoff(hx, hy, -bot_clr + 0.03, -seat_gap, standoff_r, pem_bore_r))
        upper_standoff_solids.append(make_pem_standoff(hx, hy, bt + seat_gap, cov_z_inner - 0.03, standoff_r, pem_bore_r))

    base_flange_cutouts: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    cov_flange_cutouts: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    cov_web_cutouts: list[dict[str, Any]] = []
    port_records: list[dict[str, Any]] = []

    port_map = {p["id"]: p for p in contract.get("ports", [])}
    cov_top_rects: list[tuple[str, float, float, float, float]] = []

    rf_records: list[dict[str, Any]] = []
    for rfw in ir.get("rf_windows") or []:
        w = rfw["window_mm"]
        x0, x1, y0, y1 = float(w["xmin"]), float(w["xmax"]), float(w["ymin"]), float(w["ymax"])
        cov_top_rects.append((f"RF_{rfw['target_id']}", x0, x1, y0, y1))
        rf_records.append({"target_id": rfw["target_id"], "window_xy_mm": [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)]})

    raw_side_cov: dict[str, list[tuple[str, float, float, float, float]]] = {"east": [], "west": [], "south": [], "north": []}
    pending_tool_access: list[dict[str, Any]] = []

    # Detect opposing protruding top-side connectors (e.g. West USB-C + East JST-XH RA) so one side's
    # rectangular port opens at the lower cover flange edge for 0.000 mm³ DFA slide-and-drop insertion!
    protruding_top_dirs: set[str] = set()
    for pir_p in ir.get("ports", []):
        pid_p = pir_p["port_id"]
        if pid_p not in port_map or pir_p.get("style") == "internal_clearance":
            continue
        p_p = port_map[pid_p]
        if p_p["side"] != "top":
            continue
        d_p = pir_p["direction"]
        bb_p = p_p["bbox_mm"]
        if (
            (d_p == "west" and float(bb_p["xmin"]) < -0.5)
            or (d_p == "east" and float(bb_p["xmax"]) > bw + 0.5)
            or (d_p == "south" and float(bb_p["ymin"]) < -0.5)
            or (d_p == "north" and float(bb_p["ymax"]) > bh + 0.5)
        ):
            protruding_top_dirs.add(d_p)
    opp_pair_dirs = {
        d for d, o in (("east", "west"), ("west", "east"), ("north", "south"), ("south", "north"))
        if d in protruding_top_dirs and o in protruding_top_dirs
    }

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

        if pir.get("tool_access_direction") == "top" and isinstance(pir.get("tool_access_bbox_mm"), dict):
            pending_tool_access.append(
                {
                    "port_id": pid,
                    "side": direction,
                    "port_bb": bb,
                    "tool_bb": pir["tool_access_bbox_mm"],
                    "clearance_mm": clr,
                }
            )
            # If this side port will receive an open L-bay flange interrupt, skip cutting a separate closed flange hole
            if direction in ("east", "west", "south", "north"):
                port_records.append({"port_id": pid, "direction": direction, "tool_access": "top_open_bay"})
                continue

        if direction == "top":
            cov_top_rects.append((pid, bb["xmin"] - clr, bb["xmax"] + clr, bb["ymin"] - clr, bb["ymax"] + clr))
            port_records.append({"port_id": pid, "direction": "top"})
        elif p["side"] == "bottom" and direction in ("east", "west", "south", "north"):
            s0, s1 = (
                (bb["ymin"] - clr, bb["ymax"] + clr)
                if direction in ("east", "west")
                else (bb["xmin"] - clr, bb["xmax"] + clr)
            )
            z0 = max(base_z_outer + ossb + 3.2, bb["zmin"] - 0.45)
            z1 = base_z_top + 0.5
            base_flange_cutouts[direction].append({"id": pid, "s0": s0, "s1": s1, "z0": z0, "z1": z1})
            if cov_flange_bot < bb["zmax"] + 0.5:
                raw_side_cov[direction].append((pid, s0, s1, cov_flange_bot - 0.5, bb["zmax"] + 0.5))
            port_records.append({"port_id": pid, "direction": direction, "side": "bottom"})
        elif direction in ("east", "west", "south", "north") and p["side"] == "top":
            prof = p.get("opening_profile")
            if prof is not None:
                pshape = str(prof.get("shape", "rect"))
                # When opposing walls both have protruding connectors, keep stadium/trapezoid closed
                # and open the opposing rectangular port at the bottom cover edge for clean DFA insertion.
                if pshape == "rect" and direction in opp_pair_dirs:
                    s0 = float(prof["s_min_mm"]) - clr
                    s1 = float(prof["s_max_mm"]) + clr
                    z0 = cov_flange_bot - 0.5
                    z1 = min(cov_z_outer - ossb - 3.2, float(prof["z_max_mm"]) + clr)
                    raw_side_cov[direction].append((pid, s0, s1, z0, z1))
                    port_records.append(
                        {
                            "port_id": pid,
                            "direction": direction,
                            "shape": pshape,
                            "opening_s": [round(s0, 3), round(s1, 3)],
                            "opening_z": [round(cov_flange_bot, 3), round(z1, 3)],
                        }
                    )
                    continue
                poly_sz = make_port_profile_polygon_2d(
                    prof,
                    clearance_mm=clr,
                    z_floor_min_mm=bt + 0.02,
                    mode="exact",
                )
                s0 = min(pt[0] for pt in poly_sz)
                s1 = max(pt[0] for pt in poly_sz)
                z0 = min(pt[1] for pt in poly_sz)
                z1 = min(cov_z_outer - ossb - 3.2, max(pt[1] for pt in poly_sz))
                # Clamp any top polygon vertices safely below the top bend tangent zone (SM-03)
                if max(pt[1] for pt in poly_sz) > z1:
                    poly_sz = [(sx_p, min(sz_p, z1)) for (sx_p, sz_p) in poly_sz]
                cov_flange_cutouts[direction].append(
                    {
                        "id": pid,
                        "s0": s0,
                        "s1": s1,
                        "z0": z0,
                        "z1": z1,
                        "poly_sz": poly_sz,
                        "shape": pshape,
                    }
                )
                port_records.append(
                    {
                        "port_id": pid,
                        "direction": direction,
                        "shape": pshape,
                        "opening_s": [round(s0, 3), round(s1, 3)],
                        "opening_z": [round(z0, 3), round(z1, 3)],
                    }
                )
                continue

            s0, s1 = (
                (bb["ymin"] - clr, bb["ymax"] + clr)
                if direction in ("east", "west")
                else (bb["xmin"] - clr, bb["xmax"] + clr)
            )
            z0 = max(bt - 0.05, bb["zmin"] - 0.25)
            z1 = min(cov_z_outer - ossb - 3.2, bb["zmax"] + clr)
            if z0 - cov_flange_bot < 1.52:
                z0 = cov_flange_bot - 0.5
            raw_side_cov[direction].append((pid, s0, s1, z0, z1))
            if base_z_top > bb["zmin"] + 0.5:
                base_flange_cutouts[direction].append(
                    {"id": f"{pid}_base", "s0": s0, "s1": s1, "z0": max(base_z_outer + ossb + 3.2, bb["zmin"] - 0.3), "z1": base_z_top + 0.5}
                )
            port_records.append({"port_id": pid, "direction": direction})

    for side, items in raw_side_cov.items():
        if not items:
            continue
        items.sort(key=lambda x: x[1])
        groups: list[list[tuple[str, float, float, float, float]]] = []
        for item in items:
            if groups and (item[1] - groups[-1][-1][2]) < 1.8:
                groups[-1].append(item)
            else:
                groups.append([item])
        for grp in groups:
            # Stepped-ceiling merge: each port retains its own tight z1, while only narrow (< 1.8 mm)
            # inter-port pillar gaps are removed up to the lower neighbor's ceiling.
            rects: list[tuple[float, float, float, float]] = []
            for k, (_, rs0, rs1, rz0, rz1) in enumerate(grp):
                if k > 0:
                    _, _, ps1, pz0, pz1 = grp[k - 1]
                    if rs0 > ps1:
                        rects.append((ps1 - 0.01, rs0 + 0.01, min(pz0, rz0), min(pz1, rz1)))
                rects.append((rs0, rs1, rz0, rz1))
            cov_flange_cutouts[side].append(
                {
                    "id": "+".join(x[0] for x in grp),
                    "s0": min(x[1] for x in grp),
                    "s1": max(x[2] for x in grp),
                    "z0": min(x[3] for x in grp),
                    "z1": max(x[4] for x in grp),
                    "rects": rects,
                }
            )

    # Unify any profiled (stadium/trapezoid) and adjacent rectangular flange cutouts separated by < 1.65 mm
    # into a single synchronized 3D + 2D stepped laser-cut polygon (guarantees SM-06 web >= 1.50 mm).
    for side in ("east", "west", "south", "north"):
        f_items = cov_flange_cutouts[side]
        if len(f_items) < 2:
            continue
        f_items.sort(key=lambda d: float(d["s0"]))
        merged_flange: list[dict[str, Any]] = []
        idx_f = 0
        while idx_f < len(f_items):
            grp_f = [f_items[idx_f]]
            while idx_f + 1 < len(f_items) and (float(f_items[idx_f + 1]["s0"]) - float(grp_f[-1]["s1"])) < 1.65:
                idx_f += 1
                grp_f.append(f_items[idx_f])
            if len(grp_f) == 1:
                merged_flange.append(grp_f[0])
            else:
                polys_sz: list[Polygon] = []
                for k_g, fc_g in enumerate(grp_f):
                    if fc_g.get("poly_sz"):
                        p_g = Polygon(fc_g["poly_sz"]).buffer(0)
                    else:
                        r_list = fc_g.get("rects") or [(fc_g["s0"], fc_g["s1"], fc_g["z0"], fc_g["z1"])]
                        p_g = unary_union([sbox(rs0, rz0, rs1, rz1) for rs0, rs1, rz0, rz1 in r_list]).buffer(0)
                    polys_sz.append(p_g)
                    if k_g > 0:
                        prev_g = grp_f[k_g - 1]
                        lap_p = min(1.8, 0.30 * (float(prev_g["s1"]) - float(prev_g["s0"])))
                        lap_n = min(1.8, 0.30 * (float(fc_g["s1"]) - float(fc_g["s0"])))
                        bs0 = float(prev_g["s1"]) - lap_p
                        bs1 = float(fc_g["s0"]) + lap_n
                        bz0 = min(float(prev_g["z0"]), float(fc_g["z0"]))
                        bz1 = min(float(prev_g["z1"]), float(fc_g["z1"]))
                        polys_sz.append(sbox(bs0, bz0, bs1, bz1))
                u_poly = unary_union(polys_sz).buffer(0)
                if u_poly.geom_type == "MultiPolygon":
                    u_poly = max(u_poly.geoms, key=lambda g: g.area)
                ext_coords = [(round(float(px), 4), round(float(pz), 4)) for px, pz in list(u_poly.exterior.coords)[:-1]]
                merged_flange.append(
                    {
                        "id": "+".join(str(g["id"]) for g in grp_f),
                        "s0": min(float(g["s0"]) for g in grp_f),
                        "s1": max(float(g["s1"]) for g in grp_f),
                        "z0": min(float(g["z0"]) for g in grp_f),
                        "z1": max(float(g["z1"]) for g in grp_f),
                        "poly_sz": ext_coords,
                        "shape": "stepped_profile",
                    }
                )
            idx_f += 1
        cov_flange_cutouts[side] = merged_flange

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

    min_web_sm = float(policy.get("min_web_thickness_mm", 1.5))
    top_exclusions: list[tuple[float, float, float, float]] = []
    # Add 4x coaxial top cover mounting screw holes (so top screws thread cleanly into upper PEM standoffs!)
    for mh in mholes:
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        cov_web_cutouts.append({"id": f"{mh['id']}_TOP", "kind": "circle", "cx": hx, "cy": hy, "radius": base_hole_r})
        top_exclusions.append((hx - standoff_r - 2.0, hx + standoff_r + 2.0, hy - standoff_r - 2.0, hy + standoff_r + 2.0))

    for pids, x0, x1, y0, y1 in merged_top:
        # Preserve >= min_web_sm + 0.08 mm web between top rectangular openings and coaxial mounting screw holes
        safe_gap = base_hole_r + min_web_sm + 0.08
        for mh in mholes:
            hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
            if (y0 - safe_gap) < hy < (y1 + safe_gap):
                if hx < x0 and x0 < hx + safe_gap:
                    x0 = max(x0, hx + safe_gap)
                if hx > x1 and x1 > hx - safe_gap:
                    x1 = min(x1, hx - safe_gap)
            if (x0 - safe_gap) < hx < (x1 + safe_gap):
                if hy < y0 and y0 < hy + safe_gap:
                    y0 = max(y0, hy + safe_gap)
                if hy > y1 and y1 > hy - safe_gap:
                    y1 = min(y1, hy - safe_gap)
        if x1 - x0 >= 1.5 and y1 - y0 >= 1.5:
            cov_web_cutouts.append({"id": "+".join(pids), "kind": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1})
            top_exclusions.append((x0 - 2.5, x1 + 2.5, y0 - 2.5, y1 + 2.5))

    # Compute tight per-side outer bounds satisfying both PCB clearance (>= 0.8 mm) and SM-03 (>= 3.08 mm).
    h2b_pad = min_h2b + 0.08
    min_edge_clr = 0.8
    out_x0 = -min_edge_clr - t
    out_x1 = bw + min_edge_clr + t
    out_y0 = -min_edge_clr - t
    out_y1 = bh + min_edge_clr + t

    all_web_cutouts_polys: list[Polygon] = []
    for wc in base_web_cutouts:
        all_web_cutouts_polys.append(Point(wc["cx"], wc["cy"]).buffer(wc["radius"], quad_segs=24))
    for wc in cov_web_cutouts:
        if wc["kind"] == "circle":
            all_web_cutouts_polys.append(Point(wc["cx"], wc["cy"]).buffer(wc["radius"], quad_segs=24))
        else:
            all_web_cutouts_polys.append(sbox(wc["x0"], wc["y0"], wc["x1"], wc["y1"]))

    for poly in all_web_cutouts_polys:
        bx0, by0, bx1, by1 = poly.bounds
        out_x0 = min(out_x0, bx0 - h2b_pad - ossb)
        out_x1 = max(out_x1, bx1 + h2b_pad + ossb)
        out_y0 = min(out_y0, by0 - h2b_pad - ossb)
        out_y1 = max(out_y1, by1 + h2b_pad + ossb)

    out_x0, out_x1 = round(out_x0, 3), round(out_x1, 3)
    out_y0, out_y1 = round(out_y0, 3), round(out_y1, 3)

    # Plan open-end L-bay flange interrupts for dual-axis screw terminal top screwdriver windows
    # near a bent flange (keeps SM-03 >= 3.0 mm and avoids pushing out_x0 outward away from adjacent ports!).
    cov_flange_interrupts: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    for ta in pending_tool_access:
        side = ta["side"]
        tbb = ta["tool_bb"]
        pbb = ta["port_bb"]
        if side in ("west", "east"):
            ns0 = float(tbb["ymin"]) - 0.15
            ns1 = float(tbb["ymax"]) + 0.15
            gap_s0 = min(float(pbb["ymin"]) - 0.6, ns0 - (min_h2b + 0.15))
            gap_s1 = max(float(pbb["ymax"]) + 0.6, ns1 + (min_h2b + 0.15))
            in_coord = float(tbb["xmax"]) + 0.15 if side == "west" else float(tbb["xmin"]) - 0.15
            cov_flange_interrupts[side].append(
                {
                    "port_id": ta["port_id"],
                    "gap_s0": round(gap_s0, 3),
                    "gap_s1": round(gap_s1, 3),
                    "notch_s0": round(ns0, 3),
                    "notch_s1": round(ns1, 3),
                    "notch_in_coord": round(in_coord, 3),
                }
            )
            top_exclusions.append(
                (
                    (out_x0 - 2.0) if side == "west" else (in_coord - 2.5),
                    (in_coord + 2.5) if side == "west" else (out_x1 + 2.0),
                    gap_s0 - 2.0,
                    gap_s1 + 2.0,
                )
            )
        elif side in ("south", "north"):
            ns0 = float(tbb["xmin"]) - 0.15
            ns1 = float(tbb["xmax"]) + 0.15
            gap_s0 = min(float(pbb["xmin"]) - 0.6, ns0 - (min_h2b + 0.15))
            gap_s1 = max(float(pbb["xmax"]) + 0.6, ns1 + (min_h2b + 0.15))
            in_coord = float(tbb["ymax"]) + 0.15 if side == "south" else float(tbb["ymin"]) - 0.15
            cov_flange_interrupts[side].append(
                {
                    "port_id": ta["port_id"],
                    "gap_s0": round(gap_s0, 3),
                    "gap_s1": round(gap_s1, 3),
                    "notch_s0": round(ns0, 3),
                    "notch_s1": round(ns1, 3),
                    "notch_in_coord": round(in_coord, 3),
                }
            )
            top_exclusions.append(
                (
                    gap_s0 - 2.0,
                    gap_s1 + 2.0,
                    (out_y0 - 2.0) if side == "south" else (in_coord - 2.5),
                    (in_coord + 2.5) if side == "south" else (out_y1 + 2.0),
                )
            )

    # Plan dynamic inset bezel tabs for any external port groups recessed > 1.0 mm inside the main wall.
    base_cutout_polys = [Point(wc["cx"], wc["cy"]).buffer(wc["radius"], quad_segs=24) for wc in base_web_cutouts]
    cov_cutout_polys = [
        Point(wc["cx"], wc["cy"]).buffer(wc["radius"], quad_segs=24)
        if wc["kind"] == "circle"
        else sbox(wc["x0"], wc["y0"], wc["x1"], wc["y1"])
        for wc in cov_web_cutouts
    ]
    bezel_groups = plan_flush_bezel_groups(
        contract,
        ir,
        {"east": out_x1, "west": out_x0, "south": out_y0, "north": out_y1},
        {"east": bw, "west": 0.0, "south": 0.0, "north": bh},
        trigger_recess_mm=1.0,
        target_recess_mm=0.65,
        min_wall_keep_mm=t + 0.65,
        side_margin_mm=1.7,
        merge_gap_mm=3.0,
    )
    base_inset_tabs: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    cov_inset_tabs: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    bezel_records: list[dict[str, Any]] = []
    ba = bend_allowance_mm(90.0, r_i, t, k_factor)

    for grp in bezel_groups:
        side = grp["direction"]
        host_is_base = grp["side_mount"] == "bottom"
        if not host_is_base:
            side_intrs = cov_flange_interrupts.get(side) or []
            intr_pids = {str(intr["port_id"]) for intr in side_intrs}
            if any(pid in intr_pids for pid in grp["port_ids"]):
                continue
        host_polys = base_cutout_polys if host_is_base else cov_cutout_polys
        host_tabs = base_inset_tabs if host_is_base else cov_inset_tabs
        sgn = float(grp["sign"])
        main_out = out_x0 if side == "west" else (out_x1 if side == "east" else (out_y0 if side == "south" else out_y1))
        span_lo = (out_y0 + ossb + 0.2) if side in ("west", "east") else (out_x0 + ossb + 0.2)
        span_hi = (out_y1 - ossb - 0.2) if side in ("west", "east") else (out_x1 - ossb - 0.2)
        s0 = max(span_lo, float(grp["span"][0]))
        s1 = min(span_hi, float(grp["span"][1]))
        if not host_is_base:
            for intr in cov_flange_interrupts.get(side) or []:
                g0, g1 = float(intr["gap_s0"]), float(intr["gap_s1"])
                if s0 < g0 < s1:
                    s1 = min(s1, g0)
                elif s0 < g1 < s1:
                    s0 = max(s0, g1)
        if s1 - s0 < 4.0:
            continue

        # First check if trimming tab ends inward (keeping >= 1.55 mm edge web past port_span) clears corner holes;
        # then nudge tab_out outward in 0.05 mm steps only if needed to preserve SM-03 (>= min_h2b + 0.05) on host web.
        p_s0_min = float(grp["port_span"][0]) - 1.55
        p_s1_max = float(grp["port_span"][1]) + 1.55
        chosen_out: float | None = None
        chosen_s0, chosen_s1 = s0, s1
        cand = float(grp["panel_coord"])
        for _ in range(30):
            if sgn * (cand - main_out) > 0.0:
                break
            tan_c = cand - sgn * ossb
            # Try nominal [s0, s1], then trimmed [max(s0, p_s0_min), min(s1, p_s1_max)] to clear corner MH holes
            for ts0, ts1 in ((s0, s1), (max(s0, p_s0_min), min(s1, p_s1_max))):
                if ts1 - ts0 < 4.0:
                    continue
                if side == "west":
                    bzone = sbox(tan_c - ba, ts0, tan_c, ts1)
                elif side == "east":
                    bzone = sbox(tan_c, ts0, tan_c + ba, ts1)
                elif side == "south":
                    bzone = sbox(ts0, tan_c - ba, ts1, tan_c)
                else:
                    bzone = sbox(ts0, tan_c, ts1, tan_c + ba)
                if all(p.distance(bzone) >= min_h2b + 0.05 for p in host_polys):
                    chosen_out = round(cand, 3)
                    chosen_s0, chosen_s1 = ts0, ts1
                    break
            if chosen_out is not None:
                break
            cand += sgn * 0.05

        if chosen_out is None:
            continue
        s0, s1 = chosen_s0, chosen_s1
        host_tabs[side].append({"s0": round(s0, 3), "s1": round(s1, 3), "out_coord": chosen_out})
        bezel_records.append(
            {
                "direction": side,
                "owner": "sheet_metal_base" if host_is_base else "sheet_metal_cover",
                "port_ids": grp["port_ids"],
                "panel_coord_mm": chosen_out,
                "span_mm": [round(s0, 3), round(s1, 3)],
            }
        )
        # If cover hosts an inset tab above the base rim, notch the base wall directly below so no shelf overhangs the plug.
        if not host_is_base and base_z_top >= float(grp["z_span"][0]) - 2.5:
            p_s0, p_s1 = float(grp["port_span"][0]), float(grp["port_span"][1])
            base_flange_cutouts[side].append(
                {
                    "id": f"BAY_{'_'.join(grp['port_ids'])}",
                    "s0": round(p_s0, 3),
                    "s1": round(p_s1, 3),
                    "z0": round(base_z_outer + ossb + 3.2, 3),
                    "z1": round(base_z_top + 0.5, 3),
                }
            )

    # Add laser-cut top convection vent slots (all >= 3.5 mm from bends and >= 2.2 mm web between slots)
    vent_cfg = (ir.get("features") or {}).get("vent_grille") or {}
    vent_slots_built = 0
    if vent_cfg.get("enabled", True):
        sw = float(vent_cfg.get("slot_width_mm", 2.4))
        pitch = float(vent_cfg.get("slot_pitch_mm", 5.0))
        slen = float(vent_cfg.get("slot_length_mm", 12.0))
        cov_tx0, cov_tx1 = out_x0 + ossb, out_x1 - ossb
        cov_ty0, cov_ty1 = out_y0 + ossb, out_y1 - ossb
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
        x0_out=out_x0,
        x1_out=out_x1,
        y0_out=out_y0,
        y1_out=out_y1,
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
        inset_tabs=base_inset_tabs,
    )

    cover_solid, cover_flat = _build_four_flange_tray(
        x0_out=out_x0,
        x1_out=out_x1,
        y0_out=out_y0,
        y1_out=out_y1,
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
        inset_tabs=cov_inset_tabs,
        flange_interrupts=cov_flange_interrupts,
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

    # --- STANDARD MECHANICAL HARDWARE (8x TOP+BOTTOM SCREWS, 8x PEM STANDOFFS, 4x RUBBER FEET) ---
    shank_r = round(min(pem_bore_r - 0.08, base_hole_r - 0.20), 4)
    head_r = round(float(fspec["button_head_d_mm"]) / 2.0, 4)
    head_h = float(fspec["button_head_h_mm"])
    bot_screw_solids: list[cq.Solid] = []
    top_screw_solids: list[cq.Solid] = []
    bot_screw_len = 0.0
    top_screw_len = 0.0
    for mh in mholes:
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        # Bottom screw pointing +Z upward through base into lower PEM standoff bore
        z_seat_b = round(base_z_outer - 0.03, 4)
        z_tip_b = round(min(-seat_gap - 0.50, z_seat_b + max(4.5, bot_clr * 0.72)), 4)
        bot_screw_len = round(z_tip_b - z_seat_b, 1)
        bot_screw_solids.append(
            make_socket_button_screw(
                hx, hy, z_seat_b, z_tip_b - z_seat_b, +1, head_r, head_h, shank_r, float(fspec["hex_af_mm"])
            )
        )
        # Top screw pointing -Z downward through cover into upper PEM standoff bore
        z_seat_t = round(cov_z_outer + 0.03, 4)
        z_tip_t = round(max(bt + seat_gap + 0.50, z_seat_t - max(6.0, min(10.0, (cov_z_inner - bt) * 0.65))), 4)
        top_screw_len = round(z_seat_t - z_tip_t, 1)
        top_screw_solids.append(
            make_socket_button_screw(
                hx, hy, z_seat_t, z_seat_t - z_tip_t, -1, head_r, head_h, shank_r, float(fspec["hex_af_mm"])
            )
        )

    # Rubber feet stand taller than bottom button screw heads so chassis rests softly on silicone feet!
    sm_foot_h = round(max(1.2, head_h + 0.50), 2)
    rubber_feet_shape, rubber_feet_meta = build_rubber_feet(
        (out_x0 + ossb, out_x1 - ossb, out_y0 + ossb, out_y1 - ossb),
        bottom_outer_z=base_z_outer,
        mounting_holes=mholes,
        foot_diameter_mm=7.0,
        foot_height_mm=sm_foot_h,
        screw_keepout_r_mm=max(head_r + 0.6, 3.2),
    )

    vol_base = solid_volume_mm3(base_solid)
    vol_cover = solid_volume_mm3(cover_solid)
    solids_dict: dict[str, cq.Shape] = {
        "sheet_metal_base": base_solid,
        "sheet_metal_cover": cover_solid,
    }
    if lower_standoff_solids:
        solids_dict["pem_standoffs_lower"] = cq.Compound.makeCompound(lower_standoff_solids)
    if upper_standoff_solids:
        solids_dict["pem_standoffs_upper"] = cq.Compound.makeCompound(upper_standoff_solids)
    if top_screw_solids:
        solids_dict["fasteners_top"] = cq.Compound.makeCompound(top_screw_solids)
    if bot_screw_solids:
        solids_dict["fasteners_bottom"] = cq.Compound.makeCompound(bot_screw_solids)
    solids_dict["rubber_feet"] = rubber_feet_shape

    mass_base = round(vol_base / 1000.0 * density, 3)
    mass_cover = round(vol_cover / 1000.0 * density, 3)
    bom_items: list[dict[str, Any]] = [
        {
            "part_name": "sheet_metal_base",
            "category": "enclosure",
            "spec": f"Folded Base Tray ({mat_name}, t={t:.1f}mm, R_i={r_i:.1f}mm)",
            "material": mat_name,
            "quantity": 1,
            "unit_mass_g": mass_base,
            "total_mass_g": mass_base,
        },
        {
            "part_name": "sheet_metal_cover",
            "category": "enclosure",
            "spec": f"Folded Top U-Cover ({mat_name}, t={t:.1f}mm, R_i={r_i:.1f}mm)",
            "material": mat_name,
            "quantity": 1,
            "unit_mass_g": mass_cover,
            "total_mass_g": mass_cover,
        },
    ]
    if top_screw_solids:
        m_ft = compute_shape_mass_g(solids_dict["fasteners_top"], DENSITY_SS304_G_CM3)
        bom_items.append(
            {
                "part_name": "fasteners_top",
                "category": "fastener",
                "spec": f"ISO 7380 {fspec['nominal']}x{int(round(top_screw_len))} Hex Socket Button-Head Screw (Top)",
                "material": "SS304 Stainless Steel",
                "quantity": len(top_screw_solids),
                "unit_mass_g": round(m_ft / len(top_screw_solids), 3),
                "total_mass_g": m_ft,
            }
        )
    if bot_screw_solids:
        m_fb = compute_shape_mass_g(solids_dict["fasteners_bottom"], DENSITY_SS304_G_CM3)
        bom_items.append(
            {
                "part_name": "fasteners_bottom",
                "category": "fastener",
                "spec": f"ISO 7380 {fspec['nominal']}x{int(round(bot_screw_len))} Hex Socket Button-Head Screw (Bottom)",
                "material": "SS304 Stainless Steel",
                "quantity": len(bot_screw_solids),
                "unit_mass_g": round(m_fb / len(bot_screw_solids), 3),
                "total_mass_g": m_fb,
            }
        )
    if lower_standoff_solids:
        m_sl = compute_shape_mass_g(solids_dict["pem_standoffs_lower"], DENSITY_BRASS_G_CM3)
        bom_items.append(
            {
                "part_name": "pem_standoffs_lower",
                "category": "standoff",
                "spec": f"{fspec['nominal']}x{bot_clr:.1f} PEM / Brass Threaded Standoff (Lower)",
                "material": "C36000 Brass / PEM",
                "quantity": len(lower_standoff_solids),
                "unit_mass_g": round(m_sl / len(lower_standoff_solids), 3),
                "total_mass_g": m_sl,
            }
        )
    if upper_standoff_solids:
        m_su = compute_shape_mass_g(solids_dict["pem_standoffs_upper"], DENSITY_BRASS_G_CM3)
        bom_items.append(
            {
                "part_name": "pem_standoffs_upper",
                "category": "standoff",
                "spec": f"{fspec['nominal']}x{cov_z_inner - bt:.1f} PEM / Brass Threaded Standoff (Upper)",
                "material": "C36000 Brass / PEM",
                "quantity": len(upper_standoff_solids),
                "unit_mass_g": round(m_su / len(upper_standoff_solids), 3),
                "total_mass_g": m_su,
            }
        )
    m_rf = compute_shape_mass_g(rubber_feet_shape, DENSITY_RUBBER_FOOT_G_CM3)
    bom_items.append(
        {
            "part_name": "rubber_feet",
            "category": "rubber_foot",
            "spec": f"Dia 7.0 x {sm_foot_h:.1f} mm Anti-Slip Adhesive Silicone Foot",
            "material": "Silicone Elastomer (Shore 60A)",
            "quantity": len(rubber_feet_meta),
            "unit_mass_g": round(m_rf / len(rubber_feet_meta), 3),
            "total_mass_g": m_rf,
        }
    )

    hardware_meta = {
        "fastener_nominal": fspec["nominal"],
        "fasteners_top_count": len(top_screw_solids),
        "fasteners_bottom_count": len(bot_screw_solids),
        "standoffs_lower_count": len(lower_standoff_solids),
        "standoffs_upper_count": len(upper_standoff_solids),
        "rubber_feet_count": len(rubber_feet_meta),
        "rubber_feet": rubber_feet_meta,
    }

    # --- EXPORTS (Named Multi-Body STEP + 1:1 Laser Flat DXF & SVG + 3-View Drawing + BOM) ---
    artifacts: dict[str, str] = {}
    flat_exports: dict[str, Any] = {}
    eng_drawing_meta: dict[str, Any] = {}
    bom_report: dict[str, Any] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifacts["base_3d_step"] = str(export_step(base_solid, out / "sheet_metal_base_3d.step"))
        artifacts["cover_3d_step"] = str(export_step(cover_solid, out / "sheet_metal_cover_3d.step"))
        artifacts["assembly_3d_step"] = str(export_named_assembly_step(solids_dict, out / "sheet_metal_assembly.step"))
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

        eng_drawing_meta = export_engineering_drawing(solids_dict, contract, dfm_combined, "sheet_metal", out)
        artifacts["engineering_drawing_svg"] = eng_drawing_meta["svg_path"]
        artifacts["engineering_drawing_dxf"] = eng_drawing_meta["dxf_path"]

        dfm_file = out / "dfm_report.json"
        dfm_file.write_text(json.dumps(dfm_combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        artifacts["dfm_report"] = str(dfm_file)
        bom_file = out / "mechanical_bom.json"
        bom_report = write_mechanical_bom(bom_file, contract, "sheet_metal", bom_items)
        artifacts["mechanical_bom"] = str(bom_file)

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
            "total_assembly_mass_g": round(sum(it["total_mass_g"] for it in bom_items), 2),
            "base_bbox_mm": solid_bbox_mm(base_solid),
            "cover_bbox_mm": solid_bbox_mm(cover_solid),
            "thickness_mm": t,
            "bend_radius_mm": r_i,
            "k_factor": k_factor,
            "bend_allowance_90_mm": base_flat["bend_allowance_90_mm"],
            "bend_deduction_90_mm": base_flat["bend_deduction_90_mm"],
            "vent_slots_count": vent_slots_built,
            "rf_windows": rf_records,
            "flush_bezel_tabs": bezel_records,
            "hardware": hardware_meta,
            "mechanical_bom": bom_report or {"items": bom_items},
            "engineering_drawing": eng_drawing_meta,
        },
        "ports": port_records,
        "dfm": dfm_combined,
        "artifacts": artifacts,
    }
