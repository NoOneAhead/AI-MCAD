"""OpenCASCADE 3D Printing (FDM / SLA / SLS) Enclosure Kernel.

Compiles a declarative MCAD-IR/1 specification bound to a PCB mechanical contract into:
- Dual interlocking shells (bottom tray + top lid)
- 4x heat-set insert bosses (bottom) and 45°-countersunk screw bosses (top)
- Support-free vertical compliant cantilever power button aligned to tactile switch
- Status LED viewport openings and convection ventilation grille
- Full directional port cutouts with zero overhangs > 45° and compliant bridge spans
- STEP, STL, and multi-body 3MF exports + real trimesh DFM reports
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from ..dfm.print3d_dfm import audit_print3d_shape
from ..drawing_2d import export_engineering_drawing
from ..geometry import (
    build_led_light_pipes,
    export_3mf,
    export_step,
    export_stl,
    make_box,
    make_cylinder,
    make_port_profile_polygon_2d,
    make_port_profile_solid,
    make_rounded_box,
    plan_flush_bezel_groups,
    plan_led_viewport_apertures,
    solid_bbox_mm,
    solid_volume_mm3,
)
from ..hardware import (
    DENSITY_BRASS_G_CM3,
    DENSITY_PMMA_G_CM3,
    DENSITY_RUBBER_FOOT_G_CM3,
    DENSITY_SS304_G_CM3,
    build_rubber_feet,
    compute_shape_mass_g,
    export_named_assembly_step,
    make_countersunk_hex_screw,
    make_heat_set_insert,
    select_fastener_spec,
    write_mechanical_bom,
)
from ..ir import validate_ir


def _make_45deg_top_plunger(
    wall_inner: float,
    tip_coord: float,
    center_t: float,
    width_t: float,
    z_tip_low: float,
    z_tip_high: float,
    direction: str = "west",
) -> cq.Solid:
    """Create a 45°-topside cantilever actuator nub on the TOP shell extending inward to tip_coord.

    Because the top shell prints inverted (-Z up), a 45° ramp sloping UPWARD in +Z_world
    from (tip_coord, z_tip_high) back to (wall_inner, z_tip_high + reach) becomes a 45°
    self-supporting slope on the print bed while keeping the entire plunger strictly above
    the PCB top surface (z_tip_low > board.thickness_mm) -> 0.000 mm³ PCB collision!
    """
    inward_sign = 1.0 if direction in ("west", "south") else -1.0
    reach = inward_sign * (tip_coord - wall_inner)
    z_top_wall = z_tip_high + max(0.2, reach)  # exact 45-degree slope when inverted
    anchor = wall_inner - inward_sign * 0.8
    pts = [
        (anchor, z_tip_low),
        (tip_coord, z_tip_low),
        (tip_coord, z_tip_high),
        (wall_inner, z_top_wall),
        (anchor, z_top_wall),
    ]
    if direction in ("west", "east"):
        wp = (
            cq.Workplane("XZ")
            .workplane(offset=-(center_t + width_t / 2.0))
            .polyline(pts)
            .close()
            .extrude(width_t)
        )
    else:
        wp = (
            cq.Workplane("YZ")
            .workplane(offset=center_t - width_t / 2.0)
            .polyline(pts)
            .close()
            .extrude(width_t)
        )
    return wp.solids().val()


def _make_45deg_top_button_cap(
    wall_outer: float,
    protrusion: float,
    center_t: float,
    width_t: float,
    z_low: float,
    z_high: float,
    direction: str = "west",
) -> cq.Solid:
    """Create an ergonomic 45°-chamfered outer press pad protruding outward on the inverted-print top shell."""
    outward_sign = -1.0 if direction in ("west", "south") else 1.0
    tip_coord = wall_outer + outward_sign * protrusion
    z_top_wall = z_high + protrusion  # exact 45° self-supporting slope when printed inverted
    anchor = wall_outer - outward_sign * 0.8
    pts = [
        (anchor, z_low),
        (tip_coord, z_low),
        (tip_coord, z_high),
        (wall_outer, z_top_wall),
        (anchor, z_top_wall),
    ]
    if direction in ("west", "east"):
        wp = (
            cq.Workplane("XZ")
            .workplane(offset=-(center_t + width_t / 2.0))
            .polyline(pts)
            .close()
            .extrude(width_t)
        )
    else:
        wp = (
            cq.Workplane("YZ")
            .workplane(offset=center_t - width_t / 2.0)
            .polyline(pts)
            .close()
            .extrude(width_t)
        )
    return wp.solids().val()


def _make_45deg_countersink_cone(x: float, y: float, z_outer_top: float, r_outer: float, r_inner: float) -> cq.Solid:
    """Create a 45° conical countersink descending from z_outer_top so inverted printing has <=45° slope."""
    depth = max(0.2, r_outer - r_inner)
    # Cone from z_outer_top - depth (radius r_inner) up to z_outer_top (radius r_outer)
    cone = cq.Solid.makeCone(
        r_inner,
        r_outer,
        depth,
        cq.Vector(x, y, z_outer_top - depth),
        cq.Vector(0, 0, 1),
    )
    return cone


def _make_print3d_bezel_pocket(
    direction: str,
    outer_coord: float,
    panel_coord: float,
    s0: float,
    s1: float,
    z_lo: float,
    z_hi: float,
    *,
    chamfer_top: bool = True,
) -> cq.Solid:
    """Create a support-free outer stepped I/O bezel pocket cutter.

    Uses a <=44° outward ramp at z_hi when chamfer_top=True so FDM bottom-shell printing
    (+Z up) remains strictly overhang-free (0.000 mm² overhang).
    """
    depth = abs(outer_coord - panel_coord)
    ramp_dz = depth + 0.08  # slightly flatter than 45° to absorb tessellation tolerances

    if direction in ("east", "west"):
        sign = 1.0 if direction == "east" else -1.0
        x_ext = outer_coord + sign * 1.0
        if chamfer_top:
            pts = [
                (x_ext, z_lo),
                (panel_coord, z_lo),
                (panel_coord, z_hi),
                (outer_coord, z_hi + ramp_dz),
                (x_ext, z_hi + ramp_dz),
            ]
        else:
            pts = [
                (x_ext, z_lo),
                (panel_coord, z_lo),
                (panel_coord, z_hi),
                (x_ext, z_hi),
            ]
        wp = (
            cq.Workplane("XZ")
            .workplane(offset=-s1)
            .polyline(pts)
            .close()
            .extrude(s1 - s0)
        )
        return wp.solids().val()

    # north / south
    sign = 1.0 if direction == "north" else -1.0
    y_ext = outer_coord + sign * 1.0
    if chamfer_top:
        pts = [
            (y_ext, z_lo),
            (panel_coord, z_lo),
            (panel_coord, z_hi),
            (outer_coord, z_hi + ramp_dz),
            (y_ext, z_hi + ramp_dz),
        ]
    else:
        pts = [
            (y_ext, z_lo),
            (panel_coord, z_lo),
            (panel_coord, z_hi),
            (y_ext, z_hi),
        ]
    wp = (
        cq.Workplane("YZ")
        .workplane(offset=s0)
        .polyline(pts)
        .close()
        .extrude(s1 - s0)
    )
    return wp.solids().val()


def build_print3d_enclosure(
    contract: dict[str, Any],
    ir: dict[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a declarative 3D-print MCAD-IR/1 spec into B-Rep shells, exports, and DFM audit."""
    errs = validate_ir(ir, contract)
    if errs:
        raise ValueError("Invalid MCAD-IR: " + "; ".join(errs))

    board = contract["board"]
    bw, bh, bt = float(board["width_mm"]), float(board["height_mm"]), float(board["thickness_mm"])
    max_top_z = float(contract["height_limits"]["max_top_z_mm"])

    enc = ir["enclosure"]
    wall = float(enc["wall_thickness_mm"])
    floor_t = float(enc.get("floor_thickness_mm", wall))
    roof_t = float(enc.get("roof_thickness_mm", wall))
    xy_clr = float(enc["pcb_xy_clearance_mm"])
    bot_clr = float(enc["bottom_clearance_mm"])
    top_clr = float(enc["top_clearance_mm"])
    split_z = float(enc["split_z_mm"])
    r_out = float(enc.get("outer_corner_radius_mm", 3.0))
    r_in = float(enc.get("inner_corner_radius_mm", 1.5))
    lip_h = float(enc.get("interlock_lip_height_mm", 0.0))
    seam_style = str(enc.get("seam_style", "internal_flush" if lip_h <= 0.0 else "interlocking"))
    use_flush_seam = seam_style == "internal_flush" or lip_h <= 0.0
    lip_h_eff = 0.0 if use_flush_seam else lip_h
    seam_gap = 0.15
    lip_gap = float(enc.get("interlock_radial_gap_mm", 0.2))

    # Inner cavity & outer box coordinates
    in_x0, in_x1 = -xy_clr, bw + xy_clr
    in_y0, in_y1 = -xy_clr, bh + xy_clr
    out_x0, out_x1 = in_x0 - wall, in_x1 + wall
    out_y0, out_y1 = in_y0 - wall, in_y1 + wall

    in_z0 = -bot_clr
    out_z0 = in_z0 - floor_t
    in_z1 = max_top_z + top_clr
    out_z1 = in_z1 + roof_t

    # --- 1. BOTTOM SHELL (prints bottom-down: build_up = +Z) ---
    if use_flush_seam:
        # Flush smooth exterior wall rising vertically from out_z0 to split_z (zero outer lip/step).
        bot_outer = make_rounded_box(out_x0, out_x1, out_y0, out_y1, out_z0, split_z, r_out)
        bot_cavity = make_rounded_box(in_x0, in_x1, in_y0, in_y1, in_z0, split_z + 1.0, r_in)
        bot_solid = bot_outer.cut(bot_cavity)
    else:
        # Legacy interlocking lip rising from split_z to split_z + lip_h_eff
        lip_step = max(1.25, (wall - lip_gap) / 2.0)
        lip_in_x0, lip_in_x1 = out_x0 + lip_step, out_x1 - lip_step
        lip_in_y0, lip_in_y1 = out_y0 + lip_step, out_y1 - lip_step
        r_lip = max(1.0, r_out - lip_step)  # concentric corner radius keeps uniform lip_step thickness

        bot_outer = make_rounded_box(out_x0, out_x1, out_y0, out_y1, out_z0, split_z + lip_h_eff, r_out)
        bot_cavity = make_rounded_box(in_x0, in_x1, in_y0, in_y1, in_z0, split_z + lip_h_eff + 1.0, r_in)
        bot_lip_pocket = make_rounded_box(
            lip_in_x0, lip_in_x1, lip_in_y0, lip_in_y1, split_z, split_z + lip_h_eff + 1.0, r_lip
        )
        bot_solid = bot_outer.cut(bot_cavity).cut(bot_lip_pocket)

    # Mounting standoffs with blind heat-set insert bores on bottom shell
    mnt = ir.get("mounting", {})
    bot_boss_r = float(mnt.get("bottom_boss_od_mm", 6.4)) / 2.0
    insert_r = float(mnt.get("heat_set_insert_bore_mm", 3.5)) / 2.0
    insert_depth = float(mnt.get("heat_set_insert_depth_mm", 4.2))
    seat_gap = float(mnt.get("pcb_seat_gap_mm", 0.05))

    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        boss = make_cylinder(hx, hy, out_z0 + 0.5, -seat_gap, bot_boss_r)
        bot_solid = bot_solid.fuse(boss)
        bore_z0 = max(out_z0 + 1.3, -seat_gap - insert_depth)
        bore = make_cylinder(hx, hy, bore_z0, 1.0, insert_r)
        bot_solid = bot_solid.cut(bore)

    # --- 2. TOP SHELL (prints inverted top-face-down: build_up = -Z) ---
    if use_flush_seam:
        # Flush smooth exterior wall descending vertically from out_z1 to split_z + seam_gap;
        # four coaxial M2.5 corner pillars lock alignment with zero exposed chamfer groove.
        step_w = 0.0
        z_step_lo = split_z + seam_gap
        top_outer = make_rounded_box(out_x0, out_x1, out_y0, out_y1, z_step_lo, out_z1, r_out)
        top_cavity = make_rounded_box(in_x0, in_x1, in_y0, in_y1, split_z - 1.0, in_z1, r_in)
        top_solid = top_outer.cut(top_cavity)
    else:
        # Legacy interlocking skirt stepped inward with 45° chamfer transition
        skirt_out_x0, skirt_out_x1 = lip_in_x0 + lip_gap, lip_in_x1 - lip_gap
        skirt_out_y0, skirt_out_y1 = lip_in_y0 + lip_gap, lip_in_y1 - lip_gap
        top_skirt = make_rounded_box(
            skirt_out_x0, skirt_out_x1, skirt_out_y0, skirt_out_y1, split_z + seam_gap, out_z1 - roof_t + 0.5, max(1.0, r_lip - lip_gap)
        )
        step_w = lip_step + lip_gap
        z_step_lo = split_z + lip_h_eff + seam_gap
        top_outer_chamfered = (
            cq.Workplane(obj=make_rounded_box(out_x0, out_x1, out_y0, out_y1, z_step_lo, out_z1, r_out))
            .faces("<Z")
            .edges()
            .chamfer(step_w - 0.02)
            .solids()
            .val()
        )
        top_cavity = make_rounded_box(in_x0, in_x1, in_y0, in_y1, split_z - 1.0, in_z1, r_in)
        top_solid = top_outer_chamfered.fuse(top_skirt).cut(top_cavity)

    # Top clamping bosses with 45° countersunk screw holes
    top_boss_r = float(mnt.get("top_boss_od_mm", 5.8)) / 2.0
    screw_r = float(mnt.get("screw_clearance_bore_mm", 2.8)) / 2.0
    csink_r = float(mnt.get("countersink_diameter_mm", 5.0)) / 2.0

    top_boss_zones: list[tuple[float, float, float, float]] = []
    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        pillar = make_cylinder(hx, hy, bt + seat_gap, out_z1 - 0.5, top_boss_r)
        top_solid = top_solid.fuse(pillar)
        bore = make_cylinder(hx, hy, bt - 0.5, out_z1 + 1.0, screw_r)
        csink = _make_45deg_countersink_cone(hx, hy, out_z1 + 0.02, csink_r, screw_r)
        top_solid = top_solid.cut(bore).cut(csink)
        top_boss_zones.append((hx - top_boss_r - 1.5, hx + top_boss_r + 1.5, hy - top_boss_r - 1.5, hy + top_boss_r + 1.5))

    # --- 3. DIRECTIONAL PORT CUTOUTS & COMPLIANT CANTILEVER BUTTON ---
    port_map = {p["id"]: p for p in contract.get("ports", [])}
    btn_cfg = (ir.get("features") or {}).get("cantilever_button") or {}
    top_cutout_zones: list[tuple[float, float, float, float]] = list(top_boss_zones)
    port_records: list[dict[str, Any]] = []

    # Collect top cutouts first so closely adjacent top ribbon slots (e.g. CSI0 + DSI1)
    # automatically merge instead of creating a sub-minimum-thickness sliver web.
    pending_top_rects: list[tuple[str, float, float, float, float]] = []
    # Collect low conformal side-wall ports (e.g. stadium USB-C / trapezoid Micro-HDMI below split_z)
    # so top_shell drops a flush stepped curtain down to form closed 360° 45°-self-supporting openings.
    low_profiled_by_dir: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    # Track all non-profiled rectangular side openings so adjacent stepped curtains never overlap or leave slivers.
    side_openings_by_dir: dict[str, list[tuple[float, float, float, float]]] = {"east": [], "west": [], "south": [], "north": []}
    led_viewport_ports_handled = False

    for pir in ir.get("ports", []):
        pid = pir["port_id"]
        if pid not in port_map:
            continue
        p = port_map[pid]
        bb = p["bbox_mm"]
        prof = p.get("opening_profile")
        clr = float(pir.get("clearance_mm", 0.8))
        direction = pir["direction"]
        style = pir.get("style", "cutout")

        if style == "internal_clearance":
            continue

        # Queue top-surface screwdriver tool-access window for dual-axis screw terminal blocks
        if pir.get("tool_access_direction") == "top" and isinstance(pir.get("tool_access_bbox_mm"), dict):
            tbb = pir["tool_access_bbox_mm"]
            tx0 = max(in_x0 + 0.35, float(tbb["xmin"]) - 0.15)
            tx1 = min(in_x1 - 0.35, float(tbb["xmax"]) + 0.15)
            ty0 = max(in_y0 + 0.35, float(tbb["ymin"]) - 0.15)
            ty1 = min(in_y1 - 0.35, float(tbb["ymax"]) + 0.15)
            for mh in contract.get("mounting_holes", []):
                hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
                if tx0 < hx + top_boss_r + 0.2 and tx1 > hx - top_boss_r - 0.2:
                    if hy < float(tbb["ymin"]) and ty0 < hy + top_boss_r + 0.1:
                        ty0 = max(ty0, hy + top_boss_r + 0.1)
                    if hy > float(tbb["ymax"]) and ty1 > hy - top_boss_r - 0.1:
                        ty1 = min(ty1, hy - top_boss_r - 0.1)
                if ty0 < hy + top_boss_r + 0.2 and ty1 > hy - top_boss_r - 0.2:
                    if hx < float(tbb["xmin"]) and tx0 < hx + top_boss_r + 0.1:
                        tx0 = max(tx0, hx + top_boss_r + 0.1)
                    if hx > float(tbb["xmax"]) and tx1 > hx - top_boss_r - 0.1:
                        tx1 = min(tx1, hx - top_boss_r - 0.1)
            if tx1 - tx0 >= 2.0 and ty1 - ty0 >= 2.0:
                pending_top_rects.append((f"{pid}_TOOL", tx0, tx1, ty0, ty1))

        if style == "cantilever_button" and btn_cfg.get("enabled", True) and direction in ("west", "east", "south", "north"):
            # Compliant vertical top-anchored cantilever side button integrated into the TOP shell!
            # Opens cleanly through the bottom shell wall; flexes inward directly onto the right-angle
            # switch cap center while keeping the entire 45° actuator plunger strictly ABOVE PCB top.
            bw_btn = float(btn_cfg.get("beam_width_mm", 3.4))
            slot_g = float(btn_cfg.get("relief_slot_mm", 0.9))
            act_gap = float(btn_cfg.get("actuation_gap_mm", 0.35))
            ext_nub = float(btn_cfg.get("external_nub_mm", 1.2))

            btn_z_lo = max(bt + 0.65, bb["zmin"] + 0.65)
            btn_z_hi = max(btn_z_lo + 0.5, min(bb["zmax"] - 0.25, btn_z_lo + 1.55))
            beam_root_z = min(in_z1 - 2.0, 14.0)
            plunger_w = min(bw_btn - 0.2, 2.4)

            if direction in ("west", "east"):
                ct = (bb["ymin"] + bb["ymax"]) / 2.0
                wall_in = in_x0 if direction == "west" else in_x1
                wall_out = out_x0 if direction == "west" else out_x1
                tip_coord = (bb["xmin"] - act_gap) if direction == "west" else (bb["xmax"] + act_gap)
                w_lo, w_hi = min(wall_out, wall_in), max(wall_out, wall_in)
                c_lo, c_hi = (w_lo - 2.0, w_hi + 1.0) if direction == "west" else (w_lo - 1.0, w_hi + 2.0)

                bay_t0 = ct - bw_btn / 2.0 - slot_g
                bay_t1 = ct + bw_btn / 2.0 + slot_g
                bot_bay = make_box(c_lo, c_hi, bay_t0, bay_t1, btn_z_lo - 0.5, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(bot_bay)

                finger = make_box(w_lo, w_hi, ct - bw_btn / 2.0, ct + bw_btn / 2.0, btn_z_lo, beam_root_z)
                top_solid = top_solid.fuse(finger)
                for s_t0, s_t1 in (
                    (bay_t0, ct - bw_btn / 2.0),
                    (ct + bw_btn / 2.0, bay_t1),
                ):
                    slot_cut = make_box(c_lo, c_hi, s_t0, s_t1, btn_z_lo - 1.0, beam_root_z)
                    top_solid = top_solid.cut(slot_cut)
            else:
                ct = (bb["xmin"] + bb["xmax"]) / 2.0
                wall_in = in_y0 if direction == "south" else in_y1
                wall_out = out_y0 if direction == "south" else out_y1
                tip_coord = (bb["ymin"] - act_gap) if direction == "south" else (bb["ymax"] + act_gap)
                w_lo, w_hi = min(wall_out, wall_in), max(wall_out, wall_in)
                c_lo, c_hi = (w_lo - 2.0, w_hi + 1.0) if direction == "south" else (w_lo - 1.0, w_hi + 2.0)

                bay_t0 = ct - bw_btn / 2.0 - slot_g
                bay_t1 = ct + bw_btn / 2.0 + slot_g
                bot_bay = make_box(bay_t0, bay_t1, c_lo, c_hi, btn_z_lo - 0.5, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(bot_bay)

                finger = make_box(ct - bw_btn / 2.0, ct + bw_btn / 2.0, w_lo, w_hi, btn_z_lo, beam_root_z)
                top_solid = top_solid.fuse(finger)
                for s_t0, s_t1 in (
                    (bay_t0, ct - bw_btn / 2.0),
                    (ct + bw_btn / 2.0, bay_t1),
                ):
                    slot_cut = make_box(s_t0, s_t1, c_lo, c_hi, btn_z_lo - 1.0, beam_root_z)
                    top_solid = top_solid.cut(slot_cut)

            inward_sign = 1.0 if direction in ("west", "south") else -1.0
            if inward_sign * (tip_coord - wall_in) > 0.05:
                plunger = _make_45deg_top_plunger(
                    wall_inner=wall_in,
                    tip_coord=tip_coord,
                    center_t=ct,
                    width_t=plunger_w,
                    z_tip_low=btn_z_lo,
                    z_tip_high=btn_z_hi,
                    direction=direction,
                )
                top_solid = top_solid.fuse(plunger)
            cap = _make_45deg_top_button_cap(
                wall_outer=wall_out,
                protrusion=ext_nub,
                center_t=ct,
                width_t=bw_btn,
                z_low=btn_z_lo,
                z_high=btn_z_hi + 0.6,
                direction=direction,
            )
            top_solid = top_solid.fuse(cap)
            port_records.append(
                {
                    "port_id": pid,
                    "direction": direction,
                    "style": style,
                    "actuation_gap_mm": act_gap,
                    "plunger_z_mm": [round(btn_z_lo, 3), round(btn_z_hi, 3)],
                    "plunger_width_mm": round(plunger_w, 3),
                }
            )
            continue

        # Conformal profiled side openings (stadium USB-C, 45°-trapezoid Micro-HDMI/HDMI, tight PCB-hiding rect)
        if direction in ("east", "west", "south", "north") and p["side"] == "top" and prof is not None:
            pshape = str(prof.get("shape", "rect"))
            z_floor_min = bt + 0.02
            if pshape in ("stadium", "trapezoid"):
                poly_sz = make_port_profile_polygon_2d(
                    prof,
                    clearance_mm=clr,
                    z_floor_min_mm=z_floor_min,
                    mode="print3d_45deg",
                )
                s0 = min(pt[0] for pt in poly_sz)
                s1 = max(pt[0] for pt in poly_sz)
                z0 = min(pt[1] for pt in poly_sz)
                z1 = min(in_z1 - 0.2, max(pt[1] for pt in poly_sz))
                if z1 < split_z + 0.15:
                    low_profiled_by_dir[direction].append(
                        {
                            "port_id": pid,
                            "shape": pshape,
                            "poly_sz": poly_sz,
                            "s0": s0,
                            "s1": s1,
                            "z0": z0,
                            "z1": z1,
                        }
                    )
                    continue
                # Tall profiled port crossing split_z: cut exact 45°-self-supporting profile across both shells
                if direction == "east":
                    c_lo, c_hi = in_x1 - 1.0, out_x1 + 2.0
                elif direction == "west":
                    c_lo, c_hi = out_x0 - 2.0, in_x0 + 1.0
                elif direction == "south":
                    c_lo, c_hi = out_y0 - 2.0, in_y0 + 1.0
                else:
                    c_lo, c_hi = in_y1 - 1.0, out_y1 + 2.0
                prof_cut = make_port_profile_solid(direction, c_lo, c_hi, poly_sz)
                bot_solid = bot_solid.cut(prof_cut)
                top_solid = top_solid.cut(prof_cut)
                # Ensure bottom shell stays open above profile mid-height up to split_z (zero bridge in bottom)
                z_mid = 0.5 * (z0 + z1)
                if direction in ("east", "west"):
                    bot_open = make_box(c_lo, c_hi, s0, s1, z_mid, split_z + lip_h_eff + 2.0)
                else:
                    bot_open = make_box(s0, s1, c_lo, c_hi, z_mid, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(bot_open)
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

            # Tight rectangular top-side shielded_io port with PCB-hiding sill (z0 >= bt + 0.02)
            s0 = float(prof["s_min_mm"]) - clr
            s1 = float(prof["s_max_mm"]) + clr
            z0 = max(z_floor_min, float(prof["z_min_mm"]) - min(clr, 0.14))
            z1 = min(in_z1 - 0.2, float(prof["z_max_mm"]) + clr)
            if direction == "east":
                cut_bot = make_box(in_x1 - 1.0, out_x1 + 2.0, s0, s1, z0, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(cut_bot)
                cut_top_applied = z1 > split_z + 0.35 or (float(prof["z_max_mm"]) + 0.40 > split_z + 0.15 and z1 > split_z + 0.15)
                if cut_top_applied:
                    top_solid = top_solid.cut(make_box(in_x1 - 1.0, out_x1 + 2.0, s0, s1, split_z - 1.0, z1))
                z_top_eff = z1 if cut_top_applied else split_z + 0.15
                port_records.append({"port_id": pid, "direction": direction, "shape": pshape, "opening_y": [round(s0, 3), round(s1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})
            elif direction == "west":
                cut_bot = make_box(out_x0 - 2.0, in_x0 + 1.0, s0, s1, z0, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(cut_bot)
                cut_top_applied = z1 > split_z + 0.35 or (float(prof["z_max_mm"]) + 0.40 > split_z + 0.15 and z1 > split_z + 0.15)
                if cut_top_applied:
                    top_solid = top_solid.cut(make_box(out_x0 - 2.0, in_x0 + 1.0, s0, s1, split_z - 1.0, z1))
                z_top_eff = z1 if cut_top_applied else split_z + 0.15
                port_records.append({"port_id": pid, "direction": direction, "shape": pshape, "opening_y": [round(s0, 3), round(s1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})
            elif direction == "south":
                cut_bot = make_box(s0, s1, out_y0 - 2.0, in_y0 + 1.0, z0, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(cut_bot)
                cut_top_applied = z1 > split_z + 0.35 or (float(prof["z_max_mm"]) + 0.40 > split_z + 0.15 and z1 > split_z + 0.15)
                if cut_top_applied:
                    top_solid = top_solid.cut(make_box(s0, s1, out_y0 - 2.0, in_y0 + 1.0, split_z - 1.0, z1))
                z_top_eff = z1 if cut_top_applied else split_z + 0.15
                port_records.append({"port_id": pid, "direction": direction, "shape": pshape, "opening_x": [round(s0, 3), round(s1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})
            else:
                cut_bot = make_box(s0, s1, in_y1 - 1.0, out_y1 + 2.0, z0, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(cut_bot)
                cut_top_applied = z1 > split_z + 0.35 or (float(prof["z_max_mm"]) + 0.40 > split_z + 0.15 and z1 > split_z + 0.15)
                if cut_top_applied:
                    top_solid = top_solid.cut(make_box(s0, s1, in_y1 - 1.0, out_y1 + 2.0, split_z - 1.0, z1))
                z_top_eff = z1 if cut_top_applied else split_z + 0.15
                port_records.append({"port_id": pid, "direction": direction, "shape": pshape, "opening_x": [round(s0, 3), round(s1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})
            continue

        if direction == "east":
            y0, y1 = bb["ymin"] - clr, bb["ymax"] + clr
            z0, z1 = max(in_z0 + 1.3, bb["zmin"] - 0.4), min(in_z1 - 0.2, bb["zmax"] + clr)
            # Cut cleanly through east wall spanning split_z; only notch top_shell when port top exceeds seam skirt.
            cut_bot = make_box(in_x1 - 1.0, out_x1 + 2.0, y0, y1, z0, split_z + lip_h_eff + 2.0)
            bot_solid = bot_solid.cut(cut_bot)
            cut_top_applied = z1 > split_z + 0.35 or (bb["zmax"] + 0.45 > split_z + 0.15 and z1 > split_z + 0.15)
            if cut_top_applied:
                cut_top = make_box(in_x1 - 1.0, out_x1 + 2.0, y0, y1, split_z - 1.0, z1)
                top_solid = top_solid.cut(cut_top)
            z_top_eff = z1 if cut_top_applied else split_z + 0.15
            side_openings_by_dir["east"].append((y0, y1, z0, z_top_eff))
            port_records.append({"port_id": pid, "direction": direction, "opening_y": [round(y0, 3), round(y1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})

        elif direction == "south":
            x0, x1 = bb["xmin"] - clr, bb["xmax"] + clr
            z0 = max(in_z0 + 1.3, bb["zmin"] - 0.4)
            z1 = min(in_z1 - 0.2, bb["zmax"] + clr)
            cut_bot = make_box(x0, x1, out_y0 - 2.0, in_y0 + 1.0, z0, split_z + lip_h_eff + 2.0)
            bot_solid = bot_solid.cut(cut_bot)
            # Keep top_shell inner skirt solid down to split_z + 0.15 for low ports; outer bezel pocket handles plug boot clearance.
            cut_top_applied = z1 > split_z + 0.35 or (bb["zmax"] + 0.45 > split_z + 0.15 and z1 > split_z + 0.15)
            if cut_top_applied:
                cut_top = make_box(x0, x1, out_y0 - 2.0, in_y0 + 1.0, split_z - 1.0, z1)
                top_solid = top_solid.cut(cut_top)
            z_top_eff = z1 if cut_top_applied else split_z + 0.15
            side_openings_by_dir["south"].append((x0, x1, z0, z_top_eff))
            port_records.append({"port_id": pid, "direction": direction, "opening_x": [round(x0, 3), round(x1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})

        elif direction == "north":
            x0, x1 = bb["xmin"] - clr, bb["xmax"] + clr
            z0 = max(in_z0 + 1.3, bb["zmin"] - 0.4)
            z1 = min(in_z1 - 0.2, bb["zmax"] + clr)
            cut_bot = make_box(x0, x1, in_y1 - 1.0, out_y1 + 2.0, z0, split_z + lip_h_eff + 2.0)
            bot_solid = bot_solid.cut(cut_bot)
            cut_top_applied = z1 > split_z + 0.35 or (bb["zmax"] + 0.45 > split_z + 0.15 and z1 > split_z + 0.15)
            if cut_top_applied:
                cut_top = make_box(x0, x1, in_y1 - 1.0, out_y1 + 2.0, split_z - 1.0, z1)
                top_solid = top_solid.cut(cut_top)
            z_top_eff = z1 if cut_top_applied else split_z + 0.15
            side_openings_by_dir["north"].append((x0, x1, z0, z_top_eff))
            port_records.append({"port_id": pid, "direction": direction, "opening_x": [round(x0, 3), round(x1, 3)], "opening_z": [round(z0, 3), round(z_top_eff, 3)]})

        elif direction == "west":
            y0, y1 = bb["ymin"] - clr, bb["ymax"] + clr
            if p["category"] == "card_slot":
                # MicroSD slot on bottom side (z <= 0.15): gives >= 0.20 mm corridor clearance AND >= 1.30 mm web below J_PCIE!
                z0 = max(in_z0 + 0.6, bb["zmin"] - clr)
                z1 = min(0.15, bb["zmax"] + 0.15)
                cut_sd = make_box(out_x0 - 2.0, in_x0 + 1.0, y0, y1, z0, z1)
                bot_solid = bot_solid.cut(cut_sd)
            elif style == "viewport":
                # Small LED viewport open up to split_z
                z0 = max(bt - 0.25, bb["zmin"] - 0.25)
                z1 = max(split_z + 0.2, bb["zmax"] + 1.2)
                cut_bot = make_box(out_x0 - 2.0, in_x0 + 1.0, y0, y1, z0, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(cut_bot)
                cut_top = make_box(out_x0 - 2.0, in_x0 + 1.0, y0, y1, split_z - 1.0, z1)
                top_solid = top_solid.cut(cut_top)
                side_openings_by_dir["west"].append((y0, y1, z0, z1))
            else:
                # West top-side port: bottom at 1.45 mm preserves >= 1.30 mm web above bottom card slot;
                # only notch top_shell when tight ceiling exceeds the seam skirt.
                z0 = max(bt - 0.15, bb["zmin"] - 0.15)
                z1 = min(in_z1 - 0.2, bb["zmax"] + clr)
                cut_bot = make_box(out_x0 - 2.0, in_x0 + 1.0, y0, y1, z0, split_z + lip_h_eff + 2.0)
                bot_solid = bot_solid.cut(cut_bot)
                cut_top_applied = z1 > split_z + 0.35 or (bb["zmax"] + 0.45 > split_z + 0.15 and z1 > split_z + 0.15)
                if cut_top_applied:
                    cut_top = make_box(out_x0 - 2.0, in_x0 + 1.0, y0, y1, split_z - 1.0, z1)
                    top_solid = top_solid.cut(cut_top)
                z1 = z1 if cut_top_applied else split_z + 0.15
                side_openings_by_dir["west"].append((y0, y1, z0, z1))
            port_records.append({"port_id": pid, "direction": direction, "opening_y": [round(y0, 3), round(y1, 3)], "opening_z": [round(z0, 3), round(z1, 3)]})

        elif direction == "top":
            if p["category"] == "led" and style == "viewport":
                led_viewport_ports_handled = True
                continue
            x0, x1 = bb["xmin"] - clr, bb["xmax"] + clr
            y0, y1 = bb["ymin"] - clr, bb["ymax"] + clr
            x0 = max(in_x0 + 0.25, x0)
            x1 = min(in_x1 - 0.25, x1)
            y0 = max(in_y0 + 0.25, y0)
            y1 = min(in_y1 - 0.25, y1)
            # Never gouge adjacent mounting screw pillars (prevents thin boss walls & flat overhangs)
            for mh in contract.get("mounting_holes", []):
                hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
                if y0 < hy + top_boss_r + 0.2 and y1 > hy - top_boss_r - 0.2:
                    if hx < bb["xmin"] and x0 < hx + top_boss_r + 0.05 <= bb["xmin"] - 0.25:
                        x0 = hx + top_boss_r + 0.05
                    if hx > bb["xmax"] and x1 > hx - top_boss_r - 0.05 >= bb["xmax"] + 0.25:
                        x1 = hx - top_boss_r - 0.05
                if x0 < hx + top_boss_r + 0.2 and x1 > hx - top_boss_r - 0.2:
                    if hy < bb["ymin"] and y0 < hy + top_boss_r + 0.05 <= bb["ymin"] - 0.25:
                        y0 = hy + top_boss_r + 0.05
                    if hy > bb["ymax"] and y1 > hy - top_boss_r - 0.05 >= bb["ymax"] + 0.25:
                        y1 = hy - top_boss_r - 0.05
            if x1 - x0 >= 1.5 and y1 - y0 >= 1.5:
                pending_top_rects.append((pid, x0, x1, y0, y1))

    # Merge any top cutouts closer than min_wall (1.5 mm) so no thin web sliver forms
    merged_top: list[tuple[list[str], float, float, float, float]] = []
    min_web = max(1.6, float((ir.get("dfm_policy") or {}).get("min_wall_thickness_mm", 1.2)) + 0.3)
    for pid, x0, x1, y0, y1 in pending_top_rects:
        merged = False
        for i, (ids, mx0, mx1, my0, my1) in enumerate(merged_top):
            x_close = not (x1 + min_web < mx0 or x0 - min_web > mx1)
            y_close = not (y1 + min_web < my0 or y0 - min_web > my1)
            if x_close and y_close:
                merged_top[i] = (ids + [pid], min(mx0, x0), max(mx1, x1), min(my0, y0), max(my1, y1))
                merged = True
                break
        if not merged:
            merged_top.append(([pid], x0, x1, y0, y1))

    # --- 3a. FLUSH STEPPED SPLIT-CURTAIN FOR LOW CONFORMAL SIDE PORTS (e.g. USB-C / Micro-HDMI) ---
    # Drops top_shell flush outer wall down to port centerline so bottom_shell forms the 45° lower cradle
    # (+Z self-supporting) and top_shell forms the 45° upper cap (-Z inverted self-supporting) with 0 overhang
    # and 0.15 mm seam clearance -> zero self-interference and zero bezel pockets!
    for direction, items in low_profiled_by_dir.items():
        if not items:
            continue
        items.sort(key=lambda d: d["s0"])
        groups: list[list[dict[str, Any]]] = []
        for item in items:
            if groups and (item["s0"] - groups[-1][-1]["s1"]) < 6.0:
                groups[-1].append(item)
            else:
                groups.append([item])

        if direction in ("south", "north"):
            lim_lo, lim_hi = out_x0 + r_out + 0.5, out_x1 - r_out - 0.5
            w_lo, w_hi = (out_y0, in_y0) if direction == "south" else (in_y1, out_y1)
            c_lo, c_hi = (out_y0 - 2.0, in_y0 + 1.0) if direction == "south" else (in_y1 - 1.0, out_y1 + 2.0)
        else:
            lim_lo, lim_hi = out_y0 + r_out + 0.5, out_y1 - r_out - 0.5
            w_lo, w_hi = (out_x0, in_x0) if direction == "west" else (in_x1, out_x1)
            c_lo, c_hi = (out_x0 - 2.0, in_x0 + 1.0) if direction == "west" else (in_x1 - 1.0, out_x1 + 2.0)

        neighbors = side_openings_by_dir.get(direction, [])
        for grp in groups:
            grp_s0 = min(it["s0"] for it in grp)
            grp_s1 = max(it["s1"] for it in grp)
            bay_s0 = max(lim_lo, grp_s0 - 1.8)
            bay_s1 = min(lim_hi, grp_s1 + 1.8)
            # Clamp stepped curtain shoulders so they never intrude into any adjacent side port opening.
            for ns0, ns1, _nz0, _nz1 in neighbors:
                if ns1 <= grp_s0 + 0.25:
                    bay_s0 = max(bay_s0, ns1)
                if ns0 >= grp_s1 - 0.25:
                    bay_s1 = min(bay_s1, ns0)
            z_split_local = round(
                0.5 * (max(it["z0"] for it in grp) + min(it["z1"] for it in grp)),
                3,
            )
            z_curtain_top = max(z_step_lo + 0.6, split_z + seam_gap + 0.6)
            if direction in ("south", "north"):
                bot_relief = make_box(bay_s0 - seam_gap, bay_s1 + seam_gap, c_lo, c_hi, z_split_local, split_z + lip_h_eff + 2.0)
                top_curtain = make_box(bay_s0, bay_s1, w_lo, w_hi, z_split_local + seam_gap, z_curtain_top)
            else:
                bot_relief = make_box(c_lo, c_hi, bay_s0 - seam_gap, bay_s1 + seam_gap, z_split_local, split_z + lip_h_eff + 2.0)
                top_curtain = make_box(w_lo, w_hi, bay_s0, bay_s1, z_split_local + seam_gap, z_curtain_top)
            bot_solid = bot_solid.cut(bot_relief)
            top_solid = top_solid.fuse(top_curtain)

            for it in grp:
                prof_cut = make_port_profile_solid(direction, c_lo, c_hi, it["poly_sz"])
                bot_solid = bot_solid.cut(prof_cut)
                top_solid = top_solid.cut(prof_cut)
                # If a neighboring side port sits within < min_web of this profiled opening, cleanly
                # merge the unmanufacturable inter-port sliver up to min(z1, neighbor_z1) while keeping
                # the free-side 45° profile and tight port ceiling intact (0.000 mm² overhang!).
                for ns0, ns1, nz0, nz1 in neighbors:
                    bridge_lap = min(1.5, 0.25 * (it["s1"] - it["s0"]))
                    if 0.0 <= (ns0 - it["s1"]) < min_web:
                        bs0, bs1 = it["s1"] - bridge_lap, ns0 + 0.05
                        bz0, bz1 = min(it["z0"], nz0), min(it["z1"], nz1)
                        if direction in ("south", "north"):
                            b_bot = make_box(bs0, bs1, c_lo, c_hi, bz0, split_z + lip_h_eff + 2.0)
                            b_top = make_box(bs0, bs1, c_lo, c_hi, z_split_local - 0.5, bz1)
                        else:
                            b_bot = make_box(c_lo, c_hi, bs0, bs1, bz0, split_z + lip_h_eff + 2.0)
                            b_top = make_box(c_lo, c_hi, bs0, bs1, z_split_local - 0.5, bz1)
                        bot_solid = bot_solid.cut(b_bot)
                        top_solid = top_solid.cut(b_top)
                    elif 0.0 <= (it["s0"] - ns1) < min_web:
                        bs0, bs1 = ns1 - 0.05, it["s0"] + bridge_lap
                        bz0, bz1 = min(it["z0"], nz0), min(it["z1"], nz1)
                        if direction in ("south", "north"):
                            b_bot = make_box(bs0, bs1, c_lo, c_hi, bz0, split_z + lip_h_eff + 2.0)
                            b_top = make_box(bs0, bs1, c_lo, c_hi, z_split_local - 0.5, bz1)
                        else:
                            b_bot = make_box(c_lo, c_hi, bs0, bs1, bz0, split_z + lip_h_eff + 2.0)
                            b_top = make_box(c_lo, c_hi, bs0, bs1, z_split_local - 0.5, bz1)
                        bot_solid = bot_solid.cut(b_bot)
                        top_solid = top_solid.cut(b_top)
                port_records.append(
                    {
                        "port_id": it["port_id"],
                        "direction": direction,
                        "shape": it["shape"],
                        "opening_s": [round(it["s0"], 3), round(it["s1"], 3)],
                        "opening_z": [round(it["z0"], 3), round(it["z1"], 3)],
                        "local_split_z_mm": z_split_local,
                    }
                )

    for ids, x0, x1, y0, y1 in merged_top:
        cut_roof = make_rounded_box(
            x0, x1, y0, y1, in_z1 - 1.0, out_z1 + 1.0, min(1.2, (x1 - x0) * 0.25, (y1 - y0) * 0.25)
        )
        top_solid = top_solid.cut(cut_roof)
        top_cutout_zones.append((x0 - 2.0, x1 + 2.0, y0 - 2.0, y1 + 2.0))
        for pid in ids:
            port_records.append(
                {"port_id": pid, "direction": "top", "opening_x": [round(x0, 3), round(x1, 3)], "opening_y": [round(y0, 3), round(y1, 3)]}
            )

    # --- 3a-opt. PRECISION TOP OPTICAL LED VIEWPORT APERTURES & PC/PMMA LIGHT PIPES ---
    min_wall_req = float((ir.get("dfm_policy") or {}).get("min_wall_thickness_mm", 1.2))
    led_pipes_shape: cq.Shape | None = None
    led_pipe_records: list[dict[str, Any]] = []
    if led_viewport_ports_handled:
        led_apertures = plan_led_viewport_apertures(
            contract,
            min_wall_mm=min_wall_req,
            min_slot_radius_mm=0.75,
        )
        for ap in led_apertures:
            if ap["kind"] == "circle":
                cut_led = make_cylinder(ap["cx"], ap["cy"], in_z1 - 1.0, out_z1 + 1.0, ap["radius_mm"])
            else:
                cut_led = make_rounded_box(
                    ap["x0"], ap["x1"], ap["y0"], ap["y1"], in_z1 - 1.0, out_z1 + 1.0, ap["radius_mm"]
                )
            top_solid = top_solid.cut(cut_led)
            top_cutout_zones.append((ap["x0"] - 2.0, ap["x1"] + 2.0, ap["y0"] - 2.0, ap["y1"] + 2.0))
            for pid in ap["port_ids"]:
                port_records.append(
                    {
                        "port_id": pid,
                        "direction": "top",
                        "style": "optical_light_pipe",
                        "opening_x": [round(ap["x0"], 3), round(ap["x1"], 3)],
                        "opening_y": [round(ap["y0"], 3), round(ap["y1"], 3)],
                    }
                )
        led_pipes_shape, led_pipe_records = build_led_light_pipes(
            contract,
            roof_in_z=in_z1,
            roof_out_z=out_z1,
            min_wall_mm=min_wall_req,
            min_slot_radius_mm=0.75,
        )

    # --- 3b. DYNAMIC STEPPED OUTER I/O BEZEL POCKETS (SUPPORT-FREE, FLUSH ACCESS) ---
    outer_bounds = {"east": out_x1, "west": out_x0, "south": out_y0, "north": out_y1}
    inner_bounds = {"east": in_x1, "west": in_x0, "south": in_y0, "north": in_y1}
    bezel_groups = plan_flush_bezel_groups(
        contract,
        ir,
        outer_bounds,
        inner_bounds,
        trigger_recess_mm=1.2,
        target_recess_mm=0.6,
        min_wall_keep_mm=min_wall_req + 0.1,
        side_margin_mm=1.8,
        merge_gap_mm=3.0,
    )
    bezel_records: list[dict[str, Any]] = []
    for grp in bezel_groups:
        direction = grp["direction"]
        panel_coord = float(grp["panel_coord"])
        outer_coord = float(grp["outer_coord"])
        depth = float(grp["pocket_depth_mm"])
        if direction in ("east", "west"):
            s0 = max(out_y0 + r_out + 0.1, float(grp["span"][0]))
            s1 = min(out_y1 - r_out - 0.1, float(grp["span"][1]))
        else:
            s0 = max(out_x0 + r_out + 0.1, float(grp["span"][0]))
            s1 = min(out_x1 - r_out - 0.1, float(grp["span"][1]))
        if s1 - s0 < 2.0:
            continue

        gz0, gz1 = float(grp["z_span"][0]), float(grp["z_span"][1])
        if grp["side_mount"] == "bottom":
            # Low bottom-side card slot pocket stays inside bottom_shell with a <=44° self-supporting top ramp.
            z_p_lo = max(out_z0 + 1.0, gz0 - 2.2)
            z_p_hi = min(split_z, gz1 + 0.85)
            pocket_bot = _make_print3d_bezel_pocket(direction, outer_coord, panel_coord, s0, s1, z_p_lo, z_p_hi, chamfer_top=True)
            bot_solid = bot_solid.cut(pocket_bot)
            z_rec = [round(z_p_lo, 3), round(z_p_hi, 3)]
        else:
            # Top-side I/O bezel spans split_z cleanly: open-top on bottom_shell, chamfered ceiling on top_shell.
            z_p_lo = max(out_z0 + 1.0, gz0 - 1.9)
            z_open_top = max(z_step_lo + step_w + 0.15, gz1 + 1.85)
            z_p_hi = min(in_z1 - 0.5, z_open_top + 1.5)
            pocket_bot = _make_print3d_bezel_pocket(
                direction, outer_coord, panel_coord, s0, s1, z_p_lo, split_z + lip_h_eff + 2.0, chamfer_top=False
            )
            bot_solid = bot_solid.cut(pocket_bot)
            if z_p_hi > split_z:
                pocket_top = _make_print3d_bezel_pocket(
                    direction, outer_coord, panel_coord, s0, s1, split_z - 1.0, z_p_hi, chamfer_top=True
                )
                top_solid = top_solid.cut(pocket_top)
            z_rec = [round(z_p_lo, 3), round(z_p_hi, 3)]

        bezel_records.append(
            {
                "direction": direction,
                "port_ids": grp["port_ids"],
                "panel_coord_mm": panel_coord,
                "pocket_depth_mm": depth,
                "span_mm": [round(s0, 3), round(s1, 3)],
                "z_mm": z_rec,
            }
        )

    # --- 4. TOP VENTILATION GRILLE ---
    vent_cfg = (ir.get("features") or {}).get("vent_grille") or {}
    vent_slots_built = 0
    if vent_cfg.get("enabled", True):
        sw = float(vent_cfg.get("slot_width_mm", 2.4))
        pitch = float(vent_cfg.get("slot_pitch_mm", 4.8))
        slen = float(vent_cfg.get("slot_length_mm", 12.0))
        margin = float(vent_cfg.get("margin_from_features_mm", 2.5))

        def _overlaps_excluded(x0: float, x1: float, y0: float, y1: float) -> bool:
            for ex0, ex1, ey0, ey1 in top_cutout_zones:
                if not (x1 + margin <= ex0 or x0 - margin >= ex1 or y1 + margin <= ey0 or y0 - margin >= ey1):
                    return True
            return False

        # Place neat rows of convection slots with >= 3.5 mm structural rib between rows
        y_centers = [bh * 0.36, bh * 0.66]
        x_start = in_x0 + 8.0
        x_end = in_x1 - 16.0
        for yc in y_centers:
            y0, y1 = yc - slen / 2.0, yc + slen / 2.0
            if y0 < in_y0 + 3.0 or y1 > in_y1 - 3.0:
                continue
            x = x_start
            while x + sw <= x_end:
                x0, x1 = x, x + sw
                if not _overlaps_excluded(x0, x1, y0, y1):
                    slot = make_rounded_box(x0, x1, y0, y1, in_z1 - 1.0, out_z1 + 1.0, sw * 0.45)
                    top_solid = top_solid.cut(slot)
                    vent_slots_built += 1
                x += pitch

    # --- 5. REAL DFM AUDIT ---
    policy = ir.get("dfm_policy") or {}
    dfm_bottom = audit_print3d_shape(
        bot_solid, part_name="bottom_shell", policy=policy, build_up=(0.0, 0.0, 1.0), process=ir["process"]
    )
    dfm_top = audit_print3d_shape(
        top_solid, part_name="top_shell", policy=policy, build_up=(0.0, 0.0, -1.0), process=ir["process"]
    )
    dfm_combined = {
        "process": ir["process"],
        "passed": bool(dfm_bottom["passed"] and dfm_top["passed"]),
        "parts": {
            "bottom_shell": dfm_bottom,
            "top_shell": dfm_top,
        },
    }

    # --- 5b. STANDARD MECHANICAL HARDWARE (SCREWS, BRASS HEAT-SET INSERTS, SILICONE FEET) ---
    mholes = contract.get("mounting_holes") or []
    fspec = select_fastener_spec(mholes)
    fastener_solids: list[cq.Solid] = []
    insert_solids: list[cq.Solid] = []
    screw_len_mm = 0.0
    for mh in mholes:
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        mh_r = float(mh.get("diameter_mm", 2.75)) / 2.0
        bore_z0 = max(out_z0 + 1.3, -seat_gap - insert_depth)
        ins_z0 = round(bore_z0 + 0.15, 4)
        ins_z1 = round(-seat_gap - 0.08, 4)
        ins_r_out = round(insert_r - 0.04, 4)
        ins_r_in = round(min(screw_r - 0.12, insert_r - 0.45, mh_r - 0.08), 4)
        insert_solids.append(make_heat_set_insert(hx, hy, ins_z0, ins_z1, ins_r_out, ins_r_in))

        shank_r = round(min(screw_r - 0.18, ins_r_in - 0.08, mh_r - 0.14), 4)
        head_r = round(csink_r - 0.08, 4)
        z_head_top = round(out_z1 + 0.06, 4)
        z_tip = round(ins_z0 + 0.35, 4)
        screw_len_mm = round(z_head_top - z_tip, 1)
        fastener_solids.append(
            make_countersunk_hex_screw(
                hx, hy, z_head_top, z_tip, head_r, shank_r, float(fspec["hex_af_mm"])
            )
        )

    rubber_feet_shape, rubber_feet_meta = build_rubber_feet(
        (out_x0 + r_out, out_x1 - r_out, out_y0 + r_out, out_y1 - r_out),
        bottom_outer_z=out_z0,
        mounting_holes=mholes,
        foot_diameter_mm=7.0,
        foot_height_mm=1.2,
        screw_keepout_r_mm=max(bot_boss_r, 3.2),
    )

    # --- 6. EXPORTS & MECHANICAL BOM ---
    solids_dict: dict[str, cq.Shape] = {
        "bottom_shell": bot_solid,
        "top_shell": top_solid,
    }
    if led_pipes_shape is not None:
        solids_dict["led_light_pipes"] = led_pipes_shape
    if fastener_solids:
        solids_dict["fasteners_top"] = (
            fastener_solids[0] if len(fastener_solids) == 1 else cq.Compound.makeCompound(fastener_solids)
        )
    if insert_solids:
        solids_dict["heat_set_inserts"] = (
            insert_solids[0] if len(insert_solids) == 1 else cq.Compound.makeCompound(insert_solids)
        )
    solids_dict["rubber_feet"] = rubber_feet_shape

    density = float((ir.get("material") or {}).get("density_g_cm3", 1.27))
    mat_name = str((ir.get("material") or {}).get("name", "PETG-CF"))
    vol_bot = solid_volume_mm3(bot_solid)
    vol_top = solid_volume_mm3(top_solid)
    mass_bot = round(vol_bot / 1000.0 * density, 3)
    mass_top = round(vol_top / 1000.0 * density, 3)

    bom_items: list[dict[str, Any]] = [
        {
            "part_name": "bottom_shell",
            "category": "enclosure",
            "spec": f"FDM Printed Lower Shell ({ir['name']})",
            "material": mat_name,
            "quantity": 1,
            "unit_mass_g": mass_bot,
            "total_mass_g": mass_bot,
        },
        {
            "part_name": "top_shell",
            "category": "enclosure",
            "spec": f"FDM Printed Upper Shell ({ir['name']})",
            "material": mat_name,
            "quantity": 1,
            "unit_mass_g": mass_top,
            "total_mass_g": mass_top,
        },
    ]
    if fastener_solids:
        m_all = compute_shape_mass_g(solids_dict["fasteners_top"], DENSITY_SS304_G_CM3)
        bom_items.append(
            {
                "part_name": "fasteners_top",
                "category": "fastener",
                "spec": f"ISO 10642 {fspec['nominal']}x{int(round(screw_len_mm))} Countersunk Hex Socket Screw",
                "material": "SS304 Stainless Steel",
                "quantity": len(fastener_solids),
                "unit_mass_g": round(m_all / len(fastener_solids), 3),
                "total_mass_g": m_all,
            }
        )
    if insert_solids:
        m_all = compute_shape_mass_g(solids_dict["heat_set_inserts"], DENSITY_BRASS_G_CM3)
        bom_items.append(
            {
                "part_name": "heat_set_inserts",
                "category": "insert",
                "spec": f"{fspec['nominal']}x{insert_depth:.1f} Knurled Heat-Set Threaded Insert",
                "material": "C36000 Brass",
                "quantity": len(insert_solids),
                "unit_mass_g": round(m_all / len(insert_solids), 3),
                "total_mass_g": m_all,
            }
        )
    if led_pipes_shape is not None and led_pipe_records:
        m_lp = compute_shape_mass_g(led_pipes_shape, DENSITY_PMMA_G_CM3)
        lp_qty = max(1, len(led_pipes_shape.Solids()))
        led_ch = len(led_pipe_records)
        ch_tag = f" ({led_ch}-LED Bar)" if lp_qty == 1 and led_ch > 1 else ""
        bom_items.append(
            {
                "part_name": "led_light_pipes",
                "category": "light_pipe",
                "spec": f"Optical LED Light Pipe{ch_tag} (0.15 mm Radial Fit)",
                "material": "Optical PMMA / Polycarbonate",
                "quantity": lp_qty,
                "unit_mass_g": round(m_lp / lp_qty, 3),
                "total_mass_g": m_lp,
            }
        )
    m_rf = compute_shape_mass_g(rubber_feet_shape, DENSITY_RUBBER_FOOT_G_CM3)
    bom_items.append(
        {
            "part_name": "rubber_feet",
            "category": "rubber_foot",
            "spec": "Dia 7.0 x 1.2 mm Anti-Slip Adhesive Silicone Foot",
            "material": "Silicone Elastomer (Shore 60A)",
            "quantity": len(rubber_feet_meta),
            "unit_mass_g": round(m_rf / len(rubber_feet_meta), 3),
            "total_mass_g": m_rf,
        }
    )

    hardware_meta = {
        "fastener_nominal": fspec["nominal"],
        "fasteners_top_count": len(fastener_solids),
        "fasteners_bottom_count": 0,
        "heat_set_inserts_count": len(insert_solids),
        "rubber_feet_count": len(rubber_feet_meta),
        "rubber_feet": rubber_feet_meta,
        "led_light_pipes_count": len(led_pipe_records),
    }

    artifacts: dict[str, str] = {}
    drawing_meta: dict[str, Any] = {}
    bom_report: dict[str, Any] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifacts["bottom_step"] = str(export_step(bot_solid, out / "bottom_shell.step"))
        artifacts["top_step"] = str(export_step(top_solid, out / "top_shell.step"))
        if led_pipes_shape is not None:
            artifacts["led_light_pipes_step"] = str(export_step(led_pipes_shape, out / "led_light_pipes.step"))
        artifacts["assembly_step"] = str(export_named_assembly_step(solids_dict, out / "enclosure_3dprint_assembly.step"))
        artifacts["bottom_stl"] = str(export_stl(bot_solid, out / "bottom_shell.stl"))
        artifacts["top_stl"] = str(export_stl(top_solid, out / "top_shell.stl"))
        artifacts["assembly_3mf"] = str(
            export_3mf({"bottom_shell": bot_solid, "top_shell": top_solid}, out / "enclosure_3dprint.3mf")
        )
        dfm_file = out / "dfm_report.json"
        dfm_file.write_text(json.dumps(dfm_combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        artifacts["dfm_report"] = str(dfm_file)
        bom_file = out / "mechanical_bom.json"
        bom_report = write_mechanical_bom(bom_file, contract, ir["process"], bom_items)
        artifacts["mechanical_bom"] = str(bom_file)
        drawing_meta = export_engineering_drawing(solids_dict, contract, dfm_combined, ir["process"], out)
        artifacts["engineering_drawing_svg"] = drawing_meta["svg_path"]
        artifacts["engineering_drawing_dxf"] = drawing_meta["dxf_path"]

    return {
        "process": ir["process"],
        "solids": solids_dict,
        "metrics": {
            "bottom_volume_mm3": round(vol_bot, 2),
            "top_volume_mm3": round(vol_top, 2),
            "total_mass_g": round((vol_bot + vol_top) / 1000.0 * density, 2),
            "total_assembly_mass_g": round(sum(it["total_mass_g"] for it in bom_items), 2),
            "bottom_bbox_mm": solid_bbox_mm(bot_solid),
            "top_bbox_mm": solid_bbox_mm(top_solid),
            "vent_slots_count": vent_slots_built,
            "ports_processed": len(port_records),
            "flush_bezel_pockets": bezel_records,
            "led_light_pipes": led_pipe_records,
            "hardware": hardware_meta,
            "mechanical_bom": bom_report or {"items": bom_items},
            "engineering_drawing": drawing_meta,
        },
        "ports": port_records,
        "dfm": dfm_combined,
        "artifacts": artifacts,
    }
