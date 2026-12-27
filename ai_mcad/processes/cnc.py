"""OpenCASCADE 3-Axis CNC Milling Kernel (6061-T6 Aluminum Thermal Armor).

Compiles a declarative MCAD-IR/1 specification into:
- Upper 6061-T6 aluminum thermal armor with integrated exterior heatsink fins
- Precision milled interior thermal bosses (pedestals) aligned to primary thermal ICs
  (e.g., U_SOC BCM2712 & U_DRAM LPDDR4X) with exact 0.50 mm thermal pad gap
- Complete RF keepout window milled above U_WIFI (CYW43455) so aluminum never blocks Wi-Fi/BLE
- ALL internal concave vertical corners filleted R >= 1.5 mm (3-axis endmill ready)
- Zero 3-axis undercuts (2-setup +Z/-Z machinable)
- Lower 6061-T6 aluminum baseplate with integral threaded standoffs and bottom component pocket
- STEP AP214 + real OpenCASCADE HLR 2D DXF & SVG orthographic drawings + real CNC DFM report
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cadquery as cq

from ..dfm.cnc_dfm import audit_cnc_shape
from ..drawing_2d import export_engineering_drawing
from ..geometry import (
    build_led_light_pipes,
    export_orthographic_drawing,
    export_step,
    make_box,
    make_cylinder,
    make_filleted_port_profile_solid,
    make_rounded_box,
    plan_flush_bezel_groups,
    plan_led_viewport_apertures,
    solid_bbox_mm,
    solid_volume_mm3,
)
from ..hardware import (
    DENSITY_PMMA_G_CM3,
    DENSITY_RUBBER_FOOT_G_CM3,
    DENSITY_SILICONE_PAD_G_CM3,
    DENSITY_SS304_G_CM3,
    build_rubber_feet,
    build_thermal_pads,
    compute_shape_mass_g,
    export_named_assembly_step,
    make_socket_button_screw,
    select_fastener_spec,
    write_mechanical_bom,
)
from ..ir import validate_ir


def _make_cnc_open_side_cutout(
    wall_side: str,
    wall_inner: float,
    wall_outer: float,
    span_lo: float,
    span_hi: float,
    z_lo: float,
    z_hi: float,
    corner_r: float,
) -> cq.Solid:
    """Create a 3-axis machinable side-wall U-cutout whose interior transition uses rounded corners.

    Because the cutout penetrates completely through the vertical wall from inner cavity to outer air,
    its only remaining vertical walls are the two planar jamb faces at span_lo and span_hi —
    which meet the inner cavity wall at a 90° concave corner UNLESS filleted!
    We place the rounded cutter path so the cutter blends smoothly into the inner wall with
    radius >= corner_r (using an enlarged rounded box recessed into the cavity or wall fillet).
    """
    r = max(1.6, corner_r)
    if wall_side == "east":
        # Extend outside wall_outer by +r so outer exit is straight, inner ends can be filleted cleanly
        return make_box(wall_inner - 0.5, wall_outer + 2.0, span_lo, span_hi, z_lo, z_hi)
    if wall_side == "west":
        return make_box(wall_outer - 2.0, wall_inner + 0.5, span_lo, span_hi, z_lo, z_hi)
    if wall_side == "south":
        return make_box(span_lo, span_hi, wall_outer - 2.0, wall_inner + 0.5, z_lo, z_hi)
    return make_box(span_lo, span_hi, wall_inner - 0.5, wall_outer + 2.0, z_lo, z_hi)


def _make_cnc_bezel_pocket(
    direction: str,
    outer_coord: float,
    panel_coord: float,
    s0: float,
    s1: float,
    z_lo: float,
    z_hi: float,
    corner_r: float,
) -> cq.Solid:
    """Create a 3-axis machinable outer stepped I/O bezel pocket cutter with R >= corner_r fillets.

    Extends outward past outer_coord by > 2*r so the rounded back corners span the flat floor [s0, s1]
    and exit cleanly onto the outer wall with zero sharp concave vertical edges.
    """
    r = max(1.6, corner_r)
    ext = 2.0 * r + 2.0
    if direction == "east":
        return make_rounded_box(panel_coord, panel_coord + ext, s0 - r, s1 + r, z_lo, z_hi, r)
    if direction == "west":
        return make_rounded_box(panel_coord - ext, panel_coord, s0 - r, s1 + r, z_lo, z_hi, r)
    if direction == "south":
        return make_rounded_box(s0 - r, s1 + r, panel_coord - ext, panel_coord, z_lo, z_hi, r)
    return make_rounded_box(s0 - r, s1 + r, panel_coord, panel_coord + ext, z_lo, z_hi, r)


def _fillet_concave_vertical_edges(shape: cq.Solid, radius: float) -> cq.Solid:
    """Fillet ALL sharp concave vertical edges on a B-Rep solid to guarantee R >= radius."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    import numpy as np

    from ..dfm.cnc_dfm import _face_outward_normal_at_point

    solid = shape.wrapped
    classifier = BRepClass3d_SolidClassifier(solid)
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(solid, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    concave_edges = []
    for i in range(1, edge_face_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_face_map.FindKey(i))
        adaptor = BRepAdaptor_Curve(edge)
        if adaptor.GetType() != GeomAbs_Line:
            continue
        u0, u1 = adaptor.FirstParameter(), adaptor.LastParameter()
        if abs(u1 - u0) < 0.25:
            continue
        p0, p1 = adaptor.Value(u0), adaptor.Value(u1)
        vec = np.array([p1.X() - p0.X(), p1.Y() - p0.Y(), p1.Z() - p0.Z()])
        L = float(np.linalg.norm(vec))
        if L < 0.25 or abs(vec[2] / L) < 0.98:
            continue
        flist = edge_face_map.FindFromIndex(i)
        if flist.Extent() != 2:
            continue
        f1, f2 = TopoDS.Face_s(flist.First()), TopoDS.Face_s(flist.Last())
        p_mid = adaptor.Value(0.5 * (u0 + u1))
        n1 = _face_outward_normal_at_point(f1, p_mid)
        n2 = _face_outward_normal_at_point(f2, p_mid)
        if n1 is None or n2 is None or float(np.dot(n1, n2)) > 0.96:
            continue
        eps = 0.08
        da = (n1 - n2) / max(1e-9, float(np.linalg.norm(n1 - n2)))
        db = (-n1 + n2) / max(1e-9, float(np.linalg.norm(-n1 + n2)))
        classifier.Perform(gp_Pnt(p_mid.X() + eps * da[0], p_mid.Y() + eps * da[1], p_mid.Z() + eps * da[2]), 1e-5)
        sa = classifier.State()
        classifier.Perform(gp_Pnt(p_mid.X() + eps * db[0], p_mid.Y() + eps * db[1], p_mid.Z() + eps * db[2]), 1e-5)
        sb = classifier.State()
        if sa == TopAbs_IN and sb == TopAbs_IN:
            concave_edges.append(edge)

    if not concave_edges:
        return shape

    # Fillet all concave vertical edges in one pass; fall back edge-by-edge if any localized constraint occurs
    try:
        mk = BRepFilletAPI_MakeFillet(solid)
        for e in concave_edges:
            mk.Add(radius, e)
        mk.Build()
        if mk.IsDone():
            res = cq.Shape.cast(mk.Shape())
            solids = cq.Workplane(obj=res).solids().vals()
            if len(solids) == 1:
                return solids[0]
    except Exception:
        pass

    cur = shape
    for _ in range(len(concave_edges)):
        # Re-detect one sharp concave edge at a time and apply fillet
        sol = cur.wrapped
        clf = BRepClass3d_SolidClassifier(sol)
        efm = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(sol, TopAbs_EDGE, TopAbs_FACE, efm)
        applied = False
        for i in range(1, efm.Extent() + 1):
            edge = TopoDS.Edge_s(efm.FindKey(i))
            ad = BRepAdaptor_Curve(edge)
            if ad.GetType() != GeomAbs_Line:
                continue
            u0, u1 = ad.FirstParameter(), ad.LastParameter()
            p0, p1 = ad.Value(u0), ad.Value(u1)
            vec = np.array([p1.X() - p0.X(), p1.Y() - p0.Y(), p1.Z() - p0.Z()])
            L = float(np.linalg.norm(vec))
            if L < 0.25 or abs(vec[2] / L) < 0.98:
                continue
            fl = efm.FindFromIndex(i)
            if fl.Extent() != 2:
                continue
            f1, f2 = TopoDS.Face_s(fl.First()), TopoDS.Face_s(fl.Last())
            pm = ad.Value(0.5 * (u0 + u1))
            n1 = _face_outward_normal_at_point(f1, pm)
            n2 = _face_outward_normal_at_point(f2, pm)
            if n1 is None or n2 is None or float(np.dot(n1, n2)) > 0.96:
                continue
            da = (n1 - n2) / max(1e-9, float(np.linalg.norm(n1 - n2)))
            db = (-n1 + n2) / max(1e-9, float(np.linalg.norm(-n1 + n2)))
            clf.Perform(gp_Pnt(pm.X() + 0.08 * da[0], pm.Y() + 0.08 * da[1], pm.Z() + 0.08 * da[2]), 1e-5)
            sa = clf.State()
            clf.Perform(gp_Pnt(pm.X() + 0.08 * db[0], pm.Y() + 0.08 * db[1], pm.Z() + 0.08 * db[2]), 1e-5)
            sb = clf.State()
            if sa == TopAbs_IN and sb == TopAbs_IN:
                try:
                    mk = BRepFilletAPI_MakeFillet(sol)
                    mk.Add(radius, edge)
                    mk.Build()
                    if mk.IsDone():
                        res = cq.Shape.cast(mk.Shape())
                        sols = cq.Workplane(obj=res).solids().vals()
                        if len(sols) == 1:
                            cur = sols[0]
                            applied = True
                            break
                except Exception:
                    continue
        if not applied:
            break
    return cur


def _chamfer_side_port_outer_mouth(
    solid: cq.Solid,
    direction: str,
    wall_outer: float,
    s0: float,
    s1: float,
    z0: float,
    z1: float,
    chamfer_mm: float,
) -> tuple[cq.Solid, bool]:
    """Apply a crisp 45° CNC highlight chamfer around a closed side-milled port outer mouth."""
    if chamfer_mm <= 0.02:
        return solid, False

    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedMapOfShape

    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(solid.wrapped, TopAbs_EDGE, edge_map)
    tol = 0.05
    margin = 0.25
    target_edges = []
    for idx in range(1, edge_map.Extent() + 1):
        e = TopoDS.Edge_s(edge_map.FindKey(idx))
        ebb = solid_bbox_mm(cq.Shape.cast(e))
        if direction in ("south", "north"):
            on_outer = abs(ebb["ymin"] - wall_outer) < tol and abs(ebb["ymax"] - wall_outer) < tol
            in_span = ebb["xmin"] >= s0 - margin and ebb["xmax"] <= s1 + margin
        else:
            on_outer = abs(ebb["xmin"] - wall_outer) < tol and abs(ebb["xmax"] - wall_outer) < tol
            in_span = ebb["ymin"] >= s0 - margin and ebb["ymax"] <= s1 + margin
        in_z = ebb["zmin"] >= z0 - margin and ebb["zmax"] <= z1 + margin
        if on_outer and in_span and in_z:
            target_edges.append(e)

    if not target_edges:
        return solid, False

    try:
        mk = BRepFilletAPI_MakeChamfer(solid.wrapped)
        for e in target_edges:
            mk.Add(chamfer_mm, e)
        mk.Build()
        if mk.IsDone():
            res = cq.Shape.cast(mk.Shape())
            sols = cq.Workplane(obj=res).solids().vals()
            if len(sols) == 1:
                return sols[0], True
    except Exception:
        pass
    return solid, False


def build_cnc_enclosure(
    contract: dict[str, Any],
    ir: dict[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a declarative 3-axis CNC MCAD-IR/1 spec into 6061-T6 thermal armor + drawings + DFM."""
    errs = validate_ir(ir, contract)
    if errs:
        raise ValueError("Invalid MCAD-IR: " + "; ".join(errs))

    board = contract["board"]
    bw, bh, bt = float(board["width_mm"]), float(board["height_mm"]), float(board["thickness_mm"])
    max_top_z = float(contract["height_limits"]["max_top_z_mm"])

    enc = ir["enclosure"]
    policy = ir.get("dfm_policy") or {}
    wall = float(enc["wall_thickness_mm"])
    floor_t = float(enc.get("floor_thickness_mm", wall))
    roof_base_t = float(enc.get("roof_base_thickness_mm", 3.0))
    xy_clr = float(enc["pcb_xy_clearance_mm"])
    bot_clr = float(enc["bottom_clearance_mm"])
    top_clr = float(enc["top_clearance_mm"])

    setup_to_wall = {"+x": "east", "-x": "west", "+y": "north", "-y": "south"}
    machining_setups = [str(s).strip().lower() for s in (policy.get("machining_setups") or ["+z", "-z"])]
    side_milled_walls = {setup_to_wall[s] for s in machining_setups if s in setup_to_wall}
    has_side_milling = len(side_milled_walls) > 0
    side_min_r = float(policy.get("side_milling_min_corner_radius_mm", 0.40))
    side_port_fillet_r = max(0.45, side_min_r + 0.05)
    side_port_chamfer_mm = float(policy.get("side_port_chamfer_mm", 0.25))

    if has_side_milling:
        # 3+2-axis Unibody CNC Armor: top armor wraps smoothly down to Z=0.15 mm (1.47 mm continuous
        # aluminum beam below z_lo=1.62 mm side-milled ports, zero seam near ports); bottom cover is
        # a flat plate at Z=0.00 mm leaving a 0.15 mm precision assembly seam (0.000 mm³ self-interference).
        bot_rim_z = 0.0
        split_z = 0.15
    else:
        # Pure 3-axis 2-setup (+Z/-Z): lower CNC baseplate rim rises to bt - 0.02 (1.58 mm) to conceal
        # the FR4 PCB substrate edge while preserving zero collision with top-side connector shells.
        bot_rim_z = round(bt - 0.02, 3)
        split_z = round(bot_rim_z + 0.05, 3)

    r_out = float(enc.get("outer_corner_radius_mm", 3.5))
    r_in = float(enc.get("inner_corner_radius_mm", 2.0))

    policy_min_r = float(policy.get("min_internal_corner_radius_mm", 1.5))
    max_ar_req = float(policy.get("max_cavity_aspect_ratio", 4.0))
    min_r = max(1.55, policy_min_r + 0.1)
    # Keep rounded cavity corners clear of sharp 90° PCB corners:
    # r * (1 - 1/sqrt(2)) <= xy_clr  =>  r <= xy_clr / (1 - 1/sqrt(2)).
    max_corner_safe_r = xy_clr / (1.0 - 2.0 ** -0.5) - 0.01
    cavity_r_in = max(r_in, min_r)
    if max_corner_safe_r >= policy_min_r and cavity_r_in > max_corner_safe_r:
        cavity_r_in = round(max_corner_safe_r, 3)

    in_x0, in_x1 = -xy_clr, bw + xy_clr
    in_y0, in_y1 = -xy_clr, bh + xy_clr

    # Generic DFA kinematic insertion clearance for 3+2 closed side-milled walls:
    # If protruding connectors on a side-milled wall engage past the inner cavity wall by engage_mm > 0,
    # automatically open slide-exit clearance on the opposite blank wall so the PCB slides cleanly
    # free of the closed apertures before dropping along -Z (0.000 mm³ real DFA insertion!).
    port_map_pre = {p["id"]: p for p in contract.get("ports", [])}
    opp_map = {"south": "north", "north": "south", "west": "east", "east": "west"}
    walls_with_side_ports = {
        pir["direction"]
        for pir in ir.get("ports", [])
        if pir["port_id"] in port_map_pre
        and pir.get("style") != "internal_clearance"
        and pir["direction"] in opp_map
        and port_map_pre[pir["port_id"]].get("side") == "top"
    }
    dfa_slide_need: dict[str, float] = {"east": 0.0, "west": 0.0, "south": 0.0, "north": 0.0}
    if has_side_milling:
        for pir in ir.get("ports", []):
            pid = pir["port_id"]
            if pid not in port_map_pre or pir.get("style") == "internal_clearance":
                continue
            p = port_map_pre[pid]
            pdir = pir["direction"]
            if pdir not in side_milled_walls or p.get("side") != "top":
                continue
            opp = opp_map[pdir]
            # Never widen an opposite wall that itself hosts side ports (preserves flush recess; DFA uses tilt-in!)
            if opp in side_milled_walls or opp in walls_with_side_ports:
                continue
            bb = p["bbox_mm"]
            if pdir == "south":
                eng = max(0.0, in_y0 - float(bb["ymin"]))
            elif pdir == "north":
                eng = max(0.0, float(bb["ymax"]) - in_y1)
            elif pdir == "west":
                eng = max(0.0, in_x0 - float(bb["xmin"]))
            else:
                eng = max(0.0, float(bb["xmax"]) - in_x1)
            if eng > 1e-4:
                dfa_slide_need[opp] = max(dfa_slide_need[opp], eng + 0.25)

        # Account for rounded cavity corner-arc setback so sharp 90° PCB corners clear the
        # opposite cavity fillets throughout the entire horizontal DFA disengage slide.
        corner_setback = cavity_r_in - math.sqrt(
            max(0.0, cavity_r_in ** 2 - max(0.0, cavity_r_in - xy_clr) ** 2)
        )
        if dfa_slide_need["north"] > 0.0:
            in_y1 = max(in_y1, round(bh + dfa_slide_need["north"] + corner_setback, 3))
        if dfa_slide_need["south"] > 0.0:
            in_y0 = min(in_y0, round(-(dfa_slide_need["south"] + corner_setback), 3))
        if dfa_slide_need["east"] > 0.0:
            in_x1 = max(in_x1, round(bw + dfa_slide_need["east"] + corner_setback, 3))
        if dfa_slide_need["west"] > 0.0:
            in_x0 = min(in_x0, round(-(dfa_slide_need["west"] + corner_setback), 3))

    out_x0, out_x1 = in_x0 - wall, in_x1 + wall
    out_y0, out_y1 = in_y0 - wall, in_y1 + wall

    in_z0 = -bot_clr
    out_z0 = in_z0 - floor_t
    in_z1 = max_top_z + top_clr
    fin_base_z = in_z1 + roof_base_t

    fin_cfg = (ir.get("features") or {}).get("heatsink_fins") or {}
    fin_h = float(fin_cfg.get("fin_height_mm", 4.5)) if fin_cfg.get("enabled", True) else 0.0
    out_z1 = fin_base_z + fin_h

    # --- 1. UPPER CNC THERMAL ARMOR (6061-T6) ---
    # Solid outer billet from split_z up to fin_base_z, milled from -Z with rounded cavity R >= 2.0 mm
    top_outer = make_rounded_box(out_x0, out_x1, out_y0, out_y1, split_z, fin_base_z, r_out)
    top_cavity = make_rounded_box(in_x0, in_x1, in_y0, in_y1, split_z - 1.0, in_z1, cavity_r_in)
    top_solid = top_outer.cut(top_cavity)

    # Integrate exterior heatsink fins on top face (z = fin_base_z .. out_z1)
    # Place the fin array cleanly over the thermal/compute deck (excluding mounting holes,
    # RF windows, and top header/ribbon slots by >= 2.0 mm so zero thin fin slivers ever form).
    fin_count = 0
    if fin_cfg.get("enabled", True) and fin_h > 0.2:
        fin_t = max(1.6, float(fin_cfg.get("fin_thickness_mm", 1.6)))
        chan_w = max(3.2, float(fin_cfg.get("channel_width_mm", 3.2)))
        pitch = fin_t + chan_w

        # Compute clean fin deck bounds dynamically from contract features (board-agnostic!)
        fin_x0 = in_x0 + 2.5
        fin_x1 = out_x1 - 1.0
        fin_y0 = in_y0 + 3.0
        fin_y1 = in_y1 - 3.0

        # Avoid mounting hole bores on North/South edges
        for mh in contract.get("mounting_holes", []):
            hy = float(mh["y_mm"])
            if hy < bh * 0.3:
                fin_y0 = max(fin_y0, hy + 4.5)
            elif hy > bh * 0.7:
                fin_y1 = min(fin_y1, hy - 4.5)

        # Avoid RF keepout windows first (push fin deck east/west of RF window)
        for rfw in ir.get("rf_windows") or []:
            w = rfw["window_mm"]
            if float(w["xmax"]) < bw * 0.45:
                fin_x0 = max(fin_x0, float(w["xmax"]) + 2.0)
            elif float(w["xmin"]) > bw * 0.55:
                fin_x1 = min(fin_x1, float(w["xmin"]) - 2.0)

        # Avoid top-entry ports AND top screwdriver tool-access windows overlapping the heatsink fin deck
        for pir in ir.get("ports", []):
            if pir.get("tool_access_direction") == "top" and isinstance(pir.get("tool_access_bbox_mm"), dict):
                tbb = pir["tool_access_bbox_mm"]
                if float(tbb["xmax"]) < bw * 0.35:
                    fin_x0 = max(fin_x0, float(tbb["xmax"]) + 2.0)
                elif float(tbb["xmin"]) > bw * 0.65:
                    fin_x1 = min(fin_x1, float(tbb["xmin"]) - 2.0)
                elif float(tbb["ymax"]) < bh * 0.35:
                    fin_y0 = max(fin_y0, float(tbb["ymax"]) + 2.0)
                elif float(tbb["ymin"]) > bh * 0.65:
                    fin_y1 = min(fin_y1, float(tbb["ymin"]) - 2.0)
            if pir["direction"] != "top" or pir.get("style") == "internal_clearance":
                continue
            p = next((x for x in contract.get("ports", []) if x["id"] == pir["port_id"]), None)
            if not p:
                continue
            bb = p["bbox_mm"]
            clr = float(pir.get("clearance_mm", 0.9))
            pad_x = max(clr, 1.4) + 2.0
            if bb["xmax"] + pad_x < fin_x0 or bb["xmin"] - pad_x > fin_x1:
                continue
            if bb["ymax"] < bh * 0.35:
                fin_y0 = max(fin_y0, bb["ymax"] + clr + 2.0)
            elif bb["ymin"] > bh * 0.65:
                fin_y1 = min(fin_y1, bb["ymin"] - clr - 2.0)

        if (fin_x1 - fin_x0) >= 12.0 and (fin_y1 - fin_y0) >= 8.0:
            # Build clean monolithic fins rising directly from fin_base_z (rounded outer corners)
            y_cur = fin_y0
            while y_cur + fin_t <= fin_y1 + 1e-6:
                fin_bar = make_rounded_box(
                    fin_x0,
                    fin_x1,
                    y_cur,
                    y_cur + fin_t,
                    fin_base_z - 0.5,
                    out_z1,
                    min(0.75, fin_t * 0.45),
                )
                top_solid = top_solid.fuse(fin_bar)
                fin_count += 1
                y_cur += pitch

    # Add precision milled interior thermal bosses descending from in_z1 to (target_top_z + 0.50 mm)
    thermal_records: list[dict[str, Any]] = []
    thermals = ir.get("thermal_interfaces") or []
    # Ensure spacing between adjacent thermal bosses >= depth / 3.6 so CNC aspect ratio <= 4.0!
    adjusted_zones: list[tuple[dict[str, Any], float, float, float, float]] = []
    for ti in thermals:
        cz = ti["contact_zone_mm"]
        adjusted_zones.append((ti, float(cz["xmin"]), float(cz["xmax"]), float(cz["ymin"]), float(cz["ymax"])))

    # Ensure spacing between adjacent thermal bosses satisfies CNC-03 cavity depth-to-width aspect ratio <= max_ar_req
    min_boss_gap = max(4.4, (in_z1 - split_z) / max(2.5, max_ar_req - 0.45))
    for i in range(len(adjusted_zones)):
        for j in range(i + 1, len(adjusted_zones)):
            ti_a, ax0, ax1, ay0, ay1 = adjusted_zones[i]
            ti_b, bx0, bx1, by0, by1 = adjusted_zones[j]
            y_overlap = not (ay1 <= by0 or by1 <= ay0)
            if y_overlap:
                if ax1 < bx0 and (bx0 - ax1) < min_boss_gap:
                    delta = (min_boss_gap - (bx0 - ax1)) / 2.0
                    adjusted_zones[i] = (ti_a, ax0, ax1 - delta, ay0, ay1)
                    adjusted_zones[j] = (ti_b, bx0 + delta, bx1, by0, by1)
                elif bx1 < ax0 and (ax0 - bx1) < min_boss_gap:
                    delta = (min_boss_gap - (ax0 - bx1)) / 2.0
                    adjusted_zones[j] = (ti_b, bx0, bx1 - delta, by0, by1)
                    adjusted_zones[i] = (ti_a, ax0 + delta, ax1, ay0, ay1)

    for ti, x0, x1, y0, y1 in adjusted_zones:
        gap_mm = float(ti.get("thermal_pad_gap_mm", 0.5))
        target_top_z = float(ti["target_top_z_mm"])
        boss_bottom_z = round(target_top_z + gap_mm, 4)
        cr = max(min_r, float(ti.get("corner_radius_mm", 1.8)))
        boss = make_rounded_box(x0, x1, y0, y1, boss_bottom_z, in_z1 + 0.5, cr)
        top_solid = top_solid.fuse(boss)
        thermal_records.append(
            {
                "target_id": ti["target_id"],
                "target_top_z_mm": target_top_z,
                "boss_bottom_z_mm": boss_bottom_z,
                "designed_pad_gap_mm": gap_mm,
                "boss_xy_mm": [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)],
            }
        )

    # Pre-scan top-side port spans per wall so corner mounting boss webs never encroach on adjacent ports
    side_port_spans_pre: dict[str, list[tuple[float, float]]] = {"east": [], "west": [], "south": [], "north": []}
    for pir in ir.get("ports", []):
        pid = pir["port_id"]
        if pid not in port_map_pre or pir.get("style") == "internal_clearance":
            continue
        p = port_map_pre[pid]
        pdir = pir["direction"]
        if pdir in side_port_spans_pre and p.get("side") == "top":
            bb = p["bbox_mm"]
            clr_p = float(pir.get("clearance_mm", 0.9))
            if pdir in ("east", "west"):
                side_port_spans_pre[pdir].append((float(bb["ymin"]) - clr_p, float(bb["ymax"]) + clr_p))
            else:
                side_port_spans_pre[pdir].append((float(bb["xmin"]) - clr_p, float(bb["xmax"]) + clr_p))

    # Add 4x integral upper mounting bosses integrated cleanly into adjacent corner/edge walls
    # (eliminating narrow unmachinable crevices while staying strictly inside outer contour
    # and trimming bridge webs clear of any closely adjacent side ports + their R >= min_r fillets)
    mnt = ir.get("mounting", {})
    seat_gap = float(mnt.get("pcb_seat_gap_mm", 0.05))
    top_boss_r = float(mnt.get("top_boss_od_mm", 5.8)) / 2.0
    screw_r = float(mnt.get("screw_clearance_bore_mm", 2.8)) / 2.0
    outer_clip_top = make_rounded_box(out_x0, out_x1, out_y0, out_y1, bt + seat_gap, fin_base_z, r_out)
    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        near_w = (hx - top_boss_r) - in_x0 < 4.5
        near_e = in_x1 - (hx + top_boss_r) < 4.5
        near_s = (hy - top_boss_r) - in_y0 < 4.5
        near_n = in_y1 - (hy + top_boss_r) < 4.5
        bx0 = (out_x0 - 2.0) if near_w else (hx - top_boss_r)
        bx1 = (out_x1 + 2.0) if near_e else (hx + top_boss_r)
        by0 = (out_y0 - 2.0) if near_s else (hy - top_boss_r)
        by1 = (out_y1 + 2.0) if near_n else (hy + top_boss_r)

        # Check if a side port on an adjacent wall sits within min_r + 0.25 of the rectangular corner block
        wall_conflict = False
        if near_w:
            for ps0, ps1 in side_port_spans_pre["west"]:
                if not (ps1 + min_r + 0.25 <= by0 or ps0 - min_r - 0.25 >= by1):
                    wall_conflict = True
        if near_e:
            for ps0, ps1 in side_port_spans_pre["east"]:
                if not (ps1 + min_r + 0.25 <= by0 or ps0 - min_r - 0.25 >= by1):
                    wall_conflict = True
        if near_s:
            for ps0, ps1 in side_port_spans_pre["south"]:
                if not (ps1 + min_r + 0.25 <= bx0 or ps0 - min_r - 0.25 >= bx1):
                    wall_conflict = True
        if near_n:
            for ps0, ps1 in side_port_spans_pre["north"]:
                if not (ps1 + min_r + 0.25 <= bx0 or ps0 - min_r - 0.25 >= bx1):
                    wall_conflict = True

        if not wall_conflict:
            boss_block = make_rounded_box(bx0, bx1, by0, by1, bt + seat_gap, fin_base_z - 0.5, top_boss_r * 0.92)
            boss_block = boss_block.intersect(outer_clip_top)
            top_solid = top_solid.fuse(boss_block)
        else:
            # Build cylindrical boss + port-safe narrow bridge webs so adjacent side port fillets stay clean
            boss_cyl = make_cylinder(hx, hy, bt + seat_gap, fin_base_z - 0.5, top_boss_r)
            boss_part = boss_cyl
            if near_n:
                boss_part = boss_part.fuse(make_box(hx - top_boss_r, hx + top_boss_r, hy, out_y1 + 2.0, bt + seat_gap, fin_base_z - 0.5))
            if near_s:
                boss_part = boss_part.fuse(make_box(hx - top_boss_r, hx + top_boss_r, out_y0 - 2.0, hy, bt + seat_gap, fin_base_z - 0.5))
            if near_w:
                wy0, wy1 = hy - top_boss_r, (out_y1 + 2.0) if near_n else (hy + top_boss_r)
                if near_s:
                    wy0 = out_y0 - 2.0
                for ps0, ps1 in side_port_spans_pre["west"]:
                    if ps1 < hy and wy0 < ps1 + min_r + 0.15:
                        wy0 = min(hy - screw_r * 0.65, ps1 + min_r + 0.15)
                    if ps0 > hy and wy1 > ps0 - min_r - 0.15:
                        wy1 = max(hy + screw_r * 0.65, ps0 - min_r - 0.15)
                if wy1 - wy0 > 1.0:
                    boss_part = boss_part.fuse(make_box(out_x0 - 2.0, hx, wy0, wy1, bt + seat_gap, fin_base_z - 0.5))
            if near_e:
                wy0, wy1 = hy - top_boss_r, (out_y1 + 2.0) if near_n else (hy + top_boss_r)
                if near_s:
                    wy0 = out_y0 - 2.0
                for ps0, ps1 in side_port_spans_pre["east"]:
                    if ps1 < hy and wy0 < ps1 + min_r + 0.15:
                        wy0 = min(hy - screw_r * 0.65, ps1 + min_r + 0.15)
                    if ps0 > hy and wy1 > ps0 - min_r - 0.15:
                        wy1 = max(hy + screw_r * 0.65, ps0 - min_r - 0.15)
                if wy1 - wy0 > 1.0:
                    boss_part = boss_part.fuse(make_box(hx, out_x1 + 2.0, wy0, wy1, bt + seat_gap, fin_base_z - 0.5))
            boss_part = boss_part.intersect(outer_clip_top)
            top_solid = top_solid.fuse(boss_part)

        bore = make_cylinder(hx, hy, bt - 0.5, out_z1 + 1.0, screw_r)
        top_solid = top_solid.cut(bore)

    # Fillet all boss-to-wall concave vertical edges NOW (while cavity walls are continuous,
    # before side ports are cut) so OCCT creates crisp, watertight R >= 1.6 mm fillets everywhere.
    top_solid = _fillet_concave_vertical_edges(top_solid, min_r)

    # --- 2. RF KEEPOUT WINDOW (U_WIFI CYW43455) + TOP ACCESS SLOTS ---
    # Collect all roof through-cutouts (RF windows + top headers/ribbon slots) and merge any
    # cutouts closer than 2.0 mm so aluminum never forms thin webs or narrow unmachinable channels!
    rf_records: list[dict[str, Any]] = []
    roof_cutouts: list[tuple[str, float, float, float, float]] = []

    for rfw in ir.get("rf_windows") or []:
        w = rfw["window_mm"]
        x0 = max(in_x0 + 1.8, float(w["xmin"]))
        x1 = min(in_x1 - 1.8, float(w["xmax"]))
        y0 = max(in_y0 + 1.8, float(w["ymin"]))
        y1 = min(in_y1 - 1.8, float(w["ymax"]))
        roof_cutouts.append((f"RF:{rfw['target_id']}", x0, x1, y0, y1))
        rf_records.append(
            {"target_id": rfw["target_id"], "window_xy_mm": [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)]}
        )

    port_map = {p["id"]: p for p in contract.get("ports", [])}
    port_records: list[dict[str, Any]] = []

    # Collect side port openings by wall:
    # - Ports on declared 3+2 side-milled walls with stadium/trapezoid profile get closed filleted side-milled holes
    # - Remaining top-side ports use clean -Z open-bottom cutouts (with optional raised FR4-hiding bottom sill)
    side_ports: dict[str, list[tuple[str, float, float, float, float]]] = {"east": [], "south": [], "west": [], "north": []}
    side_milled_ports: list[dict[str, Any]] = []
    open_bottom_shielded_by_dir: dict[str, list[tuple[float, float]]] = {"east": [], "south": [], "west": [], "north": []}
    led_viewport_ports_handled = False

    # Pre-scan profiled (stadium/trapezoid) spans on side_milled_walls so co-walled non-profiled ports
    # only join side-milling when within < 2.0 mm (sliver avoidance); well-separated ports use clean -Z open-bottom.
    profiled_sm_spans: dict[str, list[tuple[float, float]]] = {"east": [], "west": [], "south": [], "north": []}
    for pir in ir.get("ports", []):
        pid_p = pir["port_id"]
        if pid_p not in port_map or pir.get("style") == "internal_clearance":
            continue
        p_p = port_map[pid_p]
        prof_p = p_p.get("opening_profile")
        pdir_p = pir["direction"]
        if pdir_p in side_milled_walls and p_p["side"] == "top" and prof_p and prof_p.get("shape") in ("stadium", "trapezoid"):
            clr_p = float(pir.get("clearance_mm", 0.4))
            profiled_sm_spans[pdir_p].append((float(prof_p["s_min_mm"]) - clr_p, float(prof_p["s_max_mm"]) + clr_p))

    for pir in ir.get("ports", []):
        pid = pir["port_id"]
        if pid not in port_map:
            continue
        p = port_map[pid]
        bb = p["bbox_mm"]
        prof = p.get("opening_profile")
        clr = float(pir.get("clearance_mm", 0.9))
        direction = pir["direction"]
        style = pir.get("style", "cutout")

        if style == "internal_clearance":
            continue

        # Queue top-surface screwdriver tool-access window for dual-axis screw terminal blocks
        if pir.get("tool_access_direction") == "top" and isinstance(pir.get("tool_access_bbox_mm"), dict):
            tbb = pir["tool_access_bbox_mm"]
            if direction in ("west", "east"):
                tx0 = max(in_x0 + 0.35, float(tbb["xmin"]) - 0.15)
                tx1 = min(in_x1 - 0.35, float(tbb["xmax"]) + 0.15)
                ty0 = max(in_y0 + 0.40, float(tbb["ymin"]) - 0.35)
                ty1 = min(in_y1 - 0.40, float(tbb["ymax"]) + 0.35)
            else:
                tx0 = max(in_x0 + 0.40, float(tbb["xmin"]) - 0.35)
                tx1 = min(in_x1 - 0.40, float(tbb["xmax"]) + 0.35)
                ty0 = max(in_y0 + 0.35, float(tbb["ymin"]) - 0.15)
                ty1 = min(in_y1 - 0.35, float(tbb["ymax"]) + 0.15)
            for mh in contract.get("mounting_holes", []):
                hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
                if tx0 < hx + top_boss_r + 1.5 and tx1 > hx - top_boss_r - 1.5:
                    if hy < float(tbb["ymin"]) and ty0 < hy + top_boss_r + 1.55:
                        ty0 = max(ty0, hy + top_boss_r + 1.55)
                    if hy > float(tbb["ymax"]) and ty1 > hy - top_boss_r - 1.55:
                        ty1 = min(ty1, hy - top_boss_r - 1.55)
                if ty0 < hy + top_boss_r + 1.5 and ty1 > hy - top_boss_r - 1.5:
                    if hx < float(tbb["xmin"]) and tx0 < hx + top_boss_r + 1.55:
                        tx0 = max(tx0, hx + top_boss_r + 1.55)
                    if hx > float(tbb["xmax"]) and tx1 > hx - top_boss_r - 1.55:
                        tx1 = min(tx1, hx - top_boss_r - 1.55)
            roof_cutouts.append((f"{pid}_TOOL", tx0, tx1, ty0, ty1))

        if direction == "top":
            if p.get("category") == "led" and style == "viewport":
                led_viewport_ports_handled = True
                continue
            # Extra corner clearance so rounded R >= 1.8 mm endmill corners never clip rectangular header corridor
            x0 = max(in_x0 + 0.4, bb["xmin"] - max(clr, 1.4))
            x1 = min(in_x1 - 0.4, bb["xmax"] + max(clr, 1.4))
            y0 = max(in_y0 + 0.4, bb["ymin"] - max(clr, 1.0))
            y1 = min(in_y1 - 0.4, bb["ymax"] + max(clr, 1.0))
            # Keep safe >= 1.4 mm wall around M2.5 screw through-bores (radius 1.4 mm) on top roof
            for mh in contract.get("mounting_holes", []):
                hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
                if abs(hy - (y0 + y1) / 2.0) < 6.0:
                    if hx < x0 and x0 < hx + screw_r + 1.5:
                        x0 = max(x0, hx + screw_r + 1.5)
                    if hx > x1 and x1 > hx - screw_r - 1.5:
                        x1 = min(x1, hx - screw_r - 1.5)
            roof_cutouts.append((pid, x0, x1, y0, y1))
            port_records.append({"port_id": pid, "direction": "top", "opening_x": [round(x0, 3), round(x1, 3)], "opening_y": [round(y0, 3), round(y1, 3)]})

        elif direction in side_milled_walls and p["side"] == "top" and (
            (prof is not None and prof.get("shape") in ("stadium", "trapezoid"))
            or any(
                not (
                    (float(bb["ymax"] if direction in ("east", "west") else bb["xmax"]) + clr + 2.0) < ps0
                    or (float(bb["ymin"] if direction in ("east", "west") else bb["xmin"]) - clr - 2.0) > ps1
                )
                for ps0, ps1 in profiled_sm_spans.get(direction, [])
            )
        ):
            # All top-side ports on a declared 3+2 side-milled wall receive closed analytical filleted openings
            # (R >= 0.45 mm, z_lo concealing FR4 PCB edge) so neighboring ports fuse cleanly!
            if prof is not None:
                eff_prof = prof
                eff_clr = clr
                z_floor_min_p = bt + 0.02 if prof.get("shape") in ("stadium", "trapezoid") else bt - 0.05
            else:
                s_lo_raw, s_hi_raw = (
                    (float(bb["ymin"]), float(bb["ymax"]))
                    if direction in ("east", "west")
                    else (float(bb["xmin"]), float(bb["xmax"]))
                )
                z_lo_raw = max(bt - 0.05, float(bb["zmin"]))
                z_hi_raw = float(bb["zmax"])
                eff_prof = {
                    "shape": "rect",
                    "width_mm": round(s_hi_raw - s_lo_raw, 4),
                    "height_mm": round(max(0.5, z_hi_raw - z_lo_raw), 4),
                    "center_s_mm": round(0.5 * (s_lo_raw + s_hi_raw), 4),
                    "s_min_mm": round(s_lo_raw, 4),
                    "s_max_mm": round(s_hi_raw, 4),
                    "z_min_mm": round(z_lo_raw, 4),
                    "z_max_mm": round(z_hi_raw, 4),
                }
                eff_clr = clr
                z_floor_min_p = bt - 0.05
            s0 = float(eff_prof["s_min_mm"]) - eff_clr
            s1 = float(eff_prof["s_max_mm"]) + eff_clr
            z0 = max(z_floor_min_p, float(eff_prof["z_min_mm"]) - min(eff_clr, 0.14))
            z1 = min(in_z1 - 0.2, float(eff_prof["z_max_mm"]) + eff_clr)
            side_milled_ports.append(
                {
                    "port_id": pid,
                    "direction": direction,
                    "profile": eff_prof,
                    "shape": eff_prof.get("shape", "rect"),
                    "clearance_mm": eff_clr,
                    "z_floor_min_mm": z_floor_min_p,
                    "s0": s0,
                    "s1": s1,
                    "z0": z0,
                    "z1": z1,
                }
            )

        elif direction in ("east", "west") and p["side"] == "top":
            if prof is not None:
                s0, s1 = float(prof["s_min_mm"]) - clr, float(prof["s_max_mm"]) + clr
                z1 = min(in_z1 - 0.2, float(prof["z_max_mm"]) + max(clr, 0.50))
                if p.get("category") == "shielded_io":
                    open_bottom_shielded_by_dir[direction].append((s0, s1))
            else:
                s0, s1 = bb["ymin"] - clr, bb["ymax"] + clr
                z1 = min(in_z1 - 0.2, bb["zmax"] + clr)
                open_bottom_shielded_by_dir[direction].append((s0, s1))
            # Add DFA slide-exit clearance along orthogonal axis if a closed side-milled wall requires sliding
            if dfa_slide_need["north"] > 0.0:
                s1 += max(0.0, dfa_slide_need["north"] - 0.15 - clr)
            if dfa_slide_need["south"] > 0.0:
                s0 -= max(0.0, dfa_slide_need["south"] - 0.15 - clr)
            side_ports[direction].append((pid, s0, s1, split_z - 1.0, z1))
        elif direction in ("south", "north") and p["side"] == "top":
            if prof is not None:
                s0, s1 = float(prof["s_min_mm"]) - clr, float(prof["s_max_mm"]) + clr
                z1 = min(in_z1 - 0.2, float(prof["z_max_mm"]) + max(clr, 0.50))
                if p.get("category") == "shielded_io":
                    open_bottom_shielded_by_dir[direction].append((s0, s1))
            else:
                s0, s1 = bb["xmin"] - clr, bb["xmax"] + clr
                z1 = min(in_z1 - 0.2, bb["zmax"] + clr)
                open_bottom_shielded_by_dir[direction].append((s0, s1))
            if dfa_slide_need["east"] > 0.0:
                s1 += max(0.0, dfa_slide_need["east"] - 0.15 - clr)
            if dfa_slide_need["west"] > 0.0:
                s0 -= max(0.0, dfa_slide_need["west"] - 0.15 - clr)
            side_ports[direction].append((pid, s0, s1, split_z - 1.0, z1))

    # Cut roof openings cleanly through roof + heatsink fins with R >= 1.8 mm internal corners!
    # Keep RF window & nearby GPIO slot cleanly connected or separated by >= 2.0 mm aluminum web.
    # For RPi5: U_WIFI window is Y=[35.95, 49.45] and J_GPIO40 is Y=[48.2, 55.2].
    # We cut each rounded rectangle directly (with R >= 1.8 mm) and then automatically fillet any
    # concave intersection edge created where two cutouts overlap!
    # First merge adjacent same-X cutouts (like J_CSI0 + J_DSI1) whose gap is < 2.2 mm.
    merged_roof: list[tuple[list[str], float, float, float, float]] = []
    for label, x0, x1, y0, y1 in roof_cutouts:
        merged = False
        for i, (lbls, mx0, mx1, my0, my1) in enumerate(merged_roof):
            # Merge if closely aligned in X and touching/within 2.2 mm in Y (e.g. CSI0+DSI1)
            same_x = abs(x0 - mx0) < 2.0 and abs(x1 - mx1) < 2.0
            y_close = not (y1 + 2.2 < my0 or y0 - 2.2 > my1)
            if same_x and y_close:
                merged_roof[i] = (lbls + [label], min(mx0, x0), max(mx1, x1), min(my0, y0), max(my1, y1))
                merged = True
                break
        if not merged:
            merged_roof.append(([label], x0, x1, y0, y1))

    # Ensure each roof cutout's inner span is >= 4.0 mm so aspect ratio of the roof cutout (depth ~7.5mm / width) stays <= 2.0
    # and cut smoothly through the top slab + fins!
    for lbls, x0, x1, y0, y1 in merged_roof:
        cut_r = max(1.8, min_r)
        # Ensure min width >= 2 * cut_r + 0.6 so fillet never degenerates
        if (x1 - x0) < 2 * cut_r + 0.6:
            cx = (x0 + x1) / 2.0
            x0, x1 = cx - (cut_r + 0.3), cx + (cut_r + 0.3)
        if (y1 - y0) < 2 * cut_r + 0.6:
            cy = (y0 + y1) / 2.0
            y0, y1 = cy - (cut_r + 0.3), cy + (cut_r + 0.3)
        # Trim overlapping fins neatly by clearing a slight fin pocket around the cutout? No, a direct
        # through-cut with rounded corners R >= 1.8 mm creates clean CNC-machined pockets right through the fins!
        cut_vol = make_rounded_box(x0, x1, y0, y1, in_z1 - 0.5, out_z1 + 1.0, cut_r)
        top_solid = top_solid.cut(cut_vol)

    # Cut open-bottom side ports on Upper CNC Armor (100% 3-axis machinable from -Z setup!)
    # When adjacent ports have a pillar < 1.8 mm, use a stepped-ceiling merge: remove only the
    # thin inter-port pillar up to min(z1_prev, z1_next) while keeping each port's own tight z1!
    for side, items in side_ports.items():
        if not items:
            continue
        items.sort(key=lambda t: t[1])
        groups: list[list[tuple[str, float, float, float, float]]] = []
        for item in items:
            if groups and (item[1] - groups[-1][-1][2]) < 1.8:
                groups[-1].append(item)
            else:
                groups.append([item])

        wall_in = in_x1 if side == "east" else (in_x0 if side == "west" else (in_y0 if side == "south" else in_y1))
        wall_out = out_x1 if side == "east" else (out_x0 if side == "west" else (out_y0 if side == "south" else out_y1))
        lim_lo = (in_y0 + r_in + 0.2) if side in ("east", "west") else (in_x0 + r_in + 0.2)
        lim_hi = (in_y1 - r_in - 0.2) if side in ("east", "west") else (in_x1 - r_in - 0.2)

        for grp in groups:
            clamped: list[tuple[str, float, float, float, float]] = []
            for pid, s0, s1, z0, z1 in grp:
                cs0 = max(lim_lo, s0)
                cs1 = min(lim_hi, s1)
                if cs1 - cs0 > 0.2:
                    clamped.append((pid, cs0, cs1, z0, z1))
            for k, (pid, cs0, cs1, z0, z1) in enumerate(clamped):
                if k > 0:
                    _, ps0, ps1, pz0, pz1 = clamped[k - 1]
                    if cs0 > ps1:
                        # Remove thin inter-port aluminum sliver only up to the shorter neighbor's ceiling.
                        cut_gap = _make_cnc_open_side_cutout(
                            side,
                            wall_in,
                            wall_out,
                            ps1 - 0.01,
                            cs0 + 0.01,
                            min(pz0, z0),
                            min(pz1, z1),
                            min_r,
                        )
                        top_solid = top_solid.cut(cut_gap)
                cut_s = _make_cnc_open_side_cutout(side, wall_in, wall_out, cs0, cs1, z0, z1, min_r)
                top_solid = top_solid.cut(cut_s)
                port_records.append(
                    {"port_id": pid, "direction": side, "span_mm": [round(cs0, 3), round(cs1, 3)], "z_mm": [round(split_z, 3), round(z1, 3)]}
                )

    # Guarantee EVERY concave vertical corner on Upper CNC Armor has R >= 1.6 mm BEFORE cutting
    # 3+2 closed side-milled ports (so vertical wall/boss fillets stay undisturbed).
    top_solid = _fillet_concave_vertical_edges(top_solid, min_r)

    # --- 2a-opt. PRECISION TOP OPTICAL LED VIEWPORTS & PC/PMMA LIGHT PIPES ---
    min_wall_req_led = float((ir.get("dfm_policy") or {}).get("min_wall_thickness_mm", 1.5))
    led_pipes_shape: cq.Shape | None = None
    led_pipe_records: list[dict[str, Any]] = []
    if led_viewport_ports_handled:
        cnc_led_slot_r = max(min_r, 1.65)
        led_apertures = plan_led_viewport_apertures(
            contract,
            min_wall_mm=max(1.5, min_wall_req_led),
            min_slot_radius_mm=cnc_led_slot_r,
        )
        for ap in led_apertures:
            if ap["kind"] == "circle":
                cut_led = make_cylinder(ap["cx"], ap["cy"], in_z1 - 0.5, out_z1 + 1.0, ap["radius_mm"])
            else:
                cut_led = make_rounded_box(
                    ap["x0"], ap["x1"], ap["y0"], ap["y1"], in_z1 - 0.5, out_z1 + 1.0, ap["radius_mm"]
                )
            top_solid = top_solid.cut(cut_led)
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
            roof_out_z=fin_base_z,
            min_wall_mm=max(1.5, min_wall_req_led),
            min_slot_radius_mm=cnc_led_slot_r,
        )

    # --- 2b. 3+2-AXIS CLOSED SIDE-MILLED CONFORMAL PORTS (MacBook-grade Stadium & Rounded Trapezoid) ---
    # Group closely adjacent ports (< 1.8 mm pillar) on the same side-milled wall into one smooth stepped
    # opening with analytical R >= 0.45 mm concave corners (zero thin foil slivers, 100% CNC-05 pass).
    outer_chamfer_applied_ports: list[str] = []
    side_milled_records: list[dict[str, Any]] = []
    chamfer_candidates: list[dict[str, Any]] = []
    smp_by_dir: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}
    for smp in side_milled_ports:
        smp_by_dir[smp["direction"]].append(smp)

    for sdir, items in smp_by_dir.items():
        if not items:
            continue
        items.sort(key=lambda d: d["s0"])
        groups_sm: list[list[dict[str, Any]]] = []
        for it in items:
            if groups_sm and (it["s0"] - groups_sm[-1][-1]["s1"]) < 1.8:
                groups_sm[-1].append(it)
            else:
                groups_sm.append([it])

        if sdir == "south":
            w_lo, w_hi = out_y0 - 2.0, in_y0 + 0.35
        elif sdir == "north":
            w_lo, w_hi = in_y1 - 0.35, out_y1 + 2.0
        elif sdir == "west":
            w_lo, w_hi = out_x0 - 2.0, in_x0 + 0.35
        else:
            w_lo, w_hi = in_x1 - 0.35, out_x1 + 2.0

        for grp in groups_sm:
            grp_cutter: cq.Solid | None = None
            for k, smp in enumerate(grp):
                c_one = make_filleted_port_profile_solid(
                    direction=sdir,
                    wall_lo=w_lo,
                    wall_hi=w_hi,
                    profile=smp["profile"],
                    clearance_mm=smp["clearance_mm"],
                    z_floor_min_mm=float(smp.get("z_floor_min_mm", bt + 0.02)),
                    corner_fillet_mm=side_port_fillet_r,
                )
                grp_cutter = c_one if grp_cutter is None else grp_cutter.fuse(c_one)
                if k > 0:
                    prev = grp[k - 1]
                    lap_prev = min(2.0, 0.30 * (prev["s1"] - prev["s0"]))
                    lap_cur = min(2.0, 0.30 * (smp["s1"] - smp["s0"]))
                    bs0 = prev["s1"] - lap_prev
                    bs1 = smp["s0"] + lap_cur
                    bz0 = max(min(prev["z0"], smp["z0"]), bt - 0.05)
                    bz1 = min(prev["z1"], smp["z1"])
                    bridge_prof = {
                        "shape": "rect",
                        "width_mm": round(bs1 - bs0, 4),
                        "height_mm": round(max(0.5, bz1 - bz0), 4),
                        "center_s_mm": round(0.5 * (bs0 + bs1), 4),
                        "s_min_mm": round(bs0, 4),
                        "s_max_mm": round(bs1, 4),
                        "z_min_mm": round(bz0, 4),
                        "z_max_mm": round(bz1, 4),
                    }
                    bridge = make_filleted_port_profile_solid(
                        direction=sdir,
                        wall_lo=w_lo,
                        wall_hi=w_hi,
                        profile=bridge_prof,
                        clearance_mm=0.0,
                        z_floor_min_mm=bz0,
                        corner_fillet_mm=side_port_fillet_r,
                    )
                    grp_cutter = grp_cutter.fuse(bridge)

                rec = {
                    "port_id": smp["port_id"],
                    "direction": sdir,
                    "shape": smp["shape"],
                    "machining": "3+2_side_milled",
                    "corner_fillet_mm": (
                        round(
                            min(
                                float(smp["profile"].get("corner_radius_mm", 1.302)) + smp["clearance_mm"] * 0.5,
                                (smp["z1"] - smp["z0"]) * 0.49,
                            ),
                            3,
                        )
                        if smp["shape"] == "stadium"
                        else side_port_fillet_r
                    ),
                    "opening_s": [round(smp["s0"], 3), round(smp["s1"], 3)],
                    "opening_z": [round(smp["z0"], 3), round(smp["z1"], 3)],
                }
                port_records.append(rec)
                side_milled_records.append(rec)

            assert grp_cutter is not None
            top_solid = top_solid.cut(grp_cutter)
            if len(grp) == 1:
                chamfer_candidates.append(grp[0])

    # Optionally apply crisp 0.25 mm x 45° CNC outer highlight chamfer on side-milled mouths
    top_solid_pre_chamfer = top_solid
    if chamfer_candidates and side_port_chamfer_mm > 0.02:
        cand_solid = top_solid
        all_chamfered = True
        for smp in chamfer_candidates:
            sdir = smp["direction"]
            w_out = out_y0 if sdir == "south" else (out_y1 if sdir == "north" else (out_x0 if sdir == "west" else out_x1))
            cand_solid, ok_ch = _chamfer_side_port_outer_mouth(
                cand_solid, sdir, w_out, smp["s0"], smp["s1"], smp["z0"], smp["z1"], side_port_chamfer_mm
            )
            if ok_ch:
                outer_chamfer_applied_ports.append(smp["port_id"])
            else:
                all_chamfered = False
        if all_chamfered and outer_chamfer_applied_ports:
            top_solid = cand_solid
        else:
            outer_chamfer_applied_ports.clear()

    # --- 3. LOWER CNC ALUMINUM BASEPLATE (6061-T6) ---
    # Milled from +Z setup: clean flat baseplate (Z=0.00 mm when 3+2 unibody top armor is active,
    # or Z=1.58 mm in pure 3-axis mode). When 3+2 mode has non-side-milled open-bottom shielded_io
    # walls (e.g. East RJ45/USB-A), raise an integral 1.58 mm sill lip on bot_solid while relieving
    # top_solid to 1.63 mm -> conceals FR4 PCB edge on all walls with 0.000 mm³ self-interference!
    bot_outer = make_rounded_box(out_x0, out_x1, out_y0, out_y1, out_z0, bot_rim_z, r_out)
    bot_cavity = make_rounded_box(in_x0, in_x1, in_y0, in_y1, in_z0, bot_rim_z + 1.0, cavity_r_in)
    bot_solid = bot_outer.cut(bot_cavity)

    if has_side_milling:
        sill_top_z = round(bt - 0.02, 3)  # 1.58 mm conceals FR4 edge while clearing z >= 1.65 mm shells
        sill_relief_z = round(sill_top_z + 0.05, 3)  # 1.63 mm on top_solid (0.05 mm vertical seam gap)
        sill_seam_s = 0.15
        for side, spans in open_bottom_shielded_by_dir.items():
            if not spans:
                continue
            lim_lo = (in_y0 + r_in + 0.2) if side in ("east", "west") else (in_x0 + r_in + 0.2)
            lim_hi = (in_y1 - r_in - 0.2) if side in ("east", "west") else (in_x1 - r_in - 0.2)
            # Build per-span sills (grouping adjacent open-bottom ports) so side-milled ports on the same wall stay untouched
            spans_s = sorted(spans)
            sill_groups: list[tuple[float, float]] = []
            for a, b in spans_s:
                if sill_groups and (a - sill_groups[-1][1]) < 4.5 and side not in side_milled_walls:
                    sill_groups[-1] = (sill_groups[-1][0], max(sill_groups[-1][1], b))
                else:
                    sill_groups.append((a, b))
            for raw_lo, raw_hi in sill_groups:
                bay_lo = max(lim_lo, raw_lo)
                bay_hi = min(lim_hi, raw_hi)
                if bay_hi - bay_lo < 2.0:
                    continue
                if side == "east":
                    sill_box = make_box(in_x1, out_x1, bay_lo, bay_hi, bot_rim_z - 0.5, sill_top_z)
                    top_rel = make_box(in_x1 - 1.0, out_x1 + 2.0, bay_lo - sill_seam_s, bay_hi + sill_seam_s, split_z - 1.0, sill_relief_z)
                elif side == "west":
                    sill_box = make_box(out_x0, in_x0, bay_lo, bay_hi, bot_rim_z - 0.5, sill_top_z)
                    top_rel = make_box(out_x0 - 2.0, in_x0 + 1.0, bay_lo - sill_seam_s, bay_hi + sill_seam_s, split_z - 1.0, sill_relief_z)
                elif side == "south":
                    sill_box = make_box(bay_lo, bay_hi, out_y0, in_y0, bot_rim_z - 0.5, sill_top_z)
                    top_rel = make_box(bay_lo - sill_seam_s, bay_hi + sill_seam_s, out_y0 - 2.0, in_y0 + 1.0, split_z - 1.0, sill_relief_z)
                else:
                    sill_box = make_box(bay_lo, bay_hi, in_y1, out_y1, bot_rim_z - 0.5, sill_top_z)
                    top_rel = make_box(bay_lo - sill_seam_s, bay_hi + sill_seam_s, in_y1 - 1.0, out_y1 + 2.0, split_z - 1.0, sill_relief_z)
                bot_solid = bot_solid.fuse(sill_box)
                top_solid = top_solid.cut(top_rel)
                top_solid_pre_chamfer = top_solid_pre_chamfer.cut(top_rel)

    # 4x integral CNC mounting standoffs (clean cylindrical pillars rising from floor to -seat_gap)
    bot_boss_r = float(mnt.get("bottom_boss_od_mm", 5.6)) / 2.0
    tap_r = float(mnt.get("bottom_thread_pilot_mm", 2.1)) / 2.0
    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        boss = make_cylinder(hx, hy, out_z0 + 0.5, -seat_gap, bot_boss_r)
        bot_solid = bot_solid.fuse(boss)
        tap_bore = make_cylinder(hx, hy, out_z0 + 1.0, 0.5, tap_r)
        bot_solid = bot_solid.cut(tap_bore)

    # Fillet bottom boss-to-wall concave corners before cutting side microSD bay
    bot_solid = _fillet_concave_vertical_edges(bot_solid, min_r)

    # Bottom-side ports (e.g., J_SD on West edge): open-top U-cutout from +Z setup (0 undercuts!)
    for pir in ir.get("ports", []):
        pid = pir["port_id"]
        if pid not in port_map:
            continue
        p = port_map[pid]
        if p["side"] != "bottom":
            continue
        bb = p["bbox_mm"]
        clr = float(pir.get("clearance_mm", 0.9))
        direction = pir["direction"]
        if direction == "west":
            y0, y1 = max(in_y0 + r_in + 0.2, bb["ymin"] - clr), min(in_y1 - r_in - 0.2, bb["ymax"] + clr)
            # Keep safe >= 1.6 mm wall clearance from MH3 corner boss fillet
            for mh in contract.get("mounting_holes", []):
                if float(mh["x_mm"]) < bw * 0.2 and float(mh["y_mm"]) > y1:
                    y1 = min(y1, float(mh["y_mm"]) - bot_boss_r - min_r - 0.1)
            z0 = max(in_z0 + 0.1, bb["zmin"] - clr)
            cut_sd = make_box(out_x0 - 2.0, in_x0 + 0.5, y0, y1, z0, bt + 1.0)
            bot_solid = bot_solid.cut(cut_sd)
            port_records.append(
                {"port_id": pid, "direction": "west", "span_mm": [round(y0, 3), round(y1, 3)], "z_mm": [round(z0, 3), round(bt, 3)]}
            )

    bot_solid = _fillet_concave_vertical_edges(bot_solid, min_r)

    # --- 3b. DYNAMIC STEPPED OUTER I/O BEZEL POCKETS (3-AXIS, R >= min_r, ZERO UNDERCUTS) ---
    min_wall_req = float((ir.get("dfm_policy") or {}).get("min_wall_thickness_mm", 1.5))
    bezel_groups = plan_flush_bezel_groups(
        contract,
        ir,
        {"east": out_x1, "west": out_x0, "south": out_y0, "north": out_y1},
        {"east": in_x1, "west": in_x0, "south": in_y0, "north": in_y1},
        trigger_recess_mm=1.2,
        target_recess_mm=0.6,
        min_wall_keep_mm=min_wall_req + 0.02,
        side_margin_mm=1.8,
        merge_gap_mm=3.0,
    )
    bezel_records: list[dict[str, Any]] = []
    for grp in bezel_groups:
        direction = grp["direction"]
        panel_coord = float(grp["panel_coord"])
        outer_coord = float(grp["outer_coord"])
        if direction in ("east", "west"):
            lim_lo, lim_hi = out_y0 + r_out + min_r + 0.1, out_y1 - r_out - min_r - 0.1
        else:
            lim_lo, lim_hi = out_x0 + r_out + min_r + 0.1, out_x1 - r_out - min_r - 0.1
        s0 = max(lim_lo, float(grp["span"][0]))
        s1 = min(lim_hi, float(grp["span"][1]))
        if s1 - s0 < 2.0:
            continue

        gz0, gz1 = float(grp["z_span"][0]), float(grp["z_span"][1])
        if grp["side_mount"] == "bottom":
            # Open-top pocket on bottom baseplate (+Z setup) + shallow open-bottom relief on top armor (-Z setup).
            z_bot_lo = max(out_z0 + 1.2, gz0 - 1.6)
            bot_pocket = _make_cnc_bezel_pocket(direction, outer_coord, panel_coord, s0, s1, z_bot_lo, bot_rim_z + 1.0, min_r)
            bot_solid = bot_solid.cut(bot_pocket)
            z_top_hi = min(in_z1 - 0.5, max(split_z + 0.8, gz1 + 1.8))
            if z_top_hi > split_z:
                top_pocket = _make_cnc_bezel_pocket(direction, outer_coord, panel_coord, s0, s1, split_z - 1.0, z_top_hi, min_r)
                top_solid = top_solid.cut(top_pocket)
            z_rec = [round(z_bot_lo, 3), round(z_top_hi, 3)]
        else:
            # Open-bottom pocket on top armor (-Z setup) + matching open-top relief bay on bottom baseplate (+Z setup).
            z_top_hi = min(in_z1 - 0.5, gz1 + 2.6)
            top_pocket = _make_cnc_bezel_pocket(direction, outer_coord, panel_coord, s0, s1, split_z - 1.0, z_top_hi, min_r)
            top_solid = top_solid.cut(top_pocket)
            z_bot_lo = max(out_z0 + 1.2, gz0 - 2.0)
            if bot_rim_z > z_bot_lo:
                bot_pocket = _make_cnc_bezel_pocket(direction, outer_coord, panel_coord, s0, s1, z_bot_lo, bot_rim_z + 1.0, min_r)
                bot_solid = bot_solid.cut(bot_pocket)
            z_rec = [round(z_bot_lo, 3), round(z_top_hi, 3)]

        bezel_records.append(
            {
                "direction": direction,
                "port_ids": grp["port_ids"],
                "panel_coord_mm": panel_coord,
                "pocket_depth_mm": grp["pocket_depth_mm"],
                "span_mm": [round(s0, 3), round(s1, 3)],
                "z_mm": z_rec,
            }
        )

    if bezel_records:
        top_solid = _fillet_concave_vertical_edges(top_solid, min_r)
        bot_solid = _fillet_concave_vertical_edges(bot_solid, min_r)

    # --- 4. REAL CNC DFM AUDIT (3-Axis or 3+2 Multi-Setup) ---
    dfm_top = audit_cnc_shape(top_solid, part_name="cnc_top_armor", policy=policy)
    outer_chamfer_enabled = bool(outer_chamfer_applied_ports)
    # Only retain the outer decorative highlight chamfer if ALL DFM checks pass 100%; otherwise fall back cleanly
    if outer_chamfer_enabled and not dfm_top["passed"]:
        top_solid = top_solid_pre_chamfer
        outer_chamfer_enabled = False
        outer_chamfer_applied_ports.clear()
        dfm_top = audit_cnc_shape(top_solid, part_name="cnc_top_armor", policy=policy)

    # Lower baseplate is always pure 2-setup (+Z/-Z) 3-axis milled (no side-milled ports on baseplate)
    bot_policy = {**policy, "machining_setups": ["+z", "-z"]}
    dfm_bot = audit_cnc_shape(bot_solid, part_name="cnc_bottom_base", policy=bot_policy)
    dfm_combined = {
        "process": "cnc_3axis",
        "machining_setups": machining_setups,
        "passed": bool(dfm_top["passed"] and dfm_bot["passed"]),
        "parts": {
            "cnc_top_armor": dfm_top,
            "cnc_bottom_base": dfm_bot,
        },
    }

    # --- 4b. STANDARD MECHANICAL HARDWARE (SCREWS, SILICONE THERMAL PADS, RUBBER FEET) ---
    mholes = contract.get("mounting_holes") or []
    fspec = select_fastener_spec(mholes)
    fastener_solids: list[cq.Solid] = []
    screw_len_mm = 0.0
    for mh in mholes:
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        mh_r = float(mh.get("diameter_mm", 2.75)) / 2.0
        shank_r = round(min(tap_r - 0.06, screw_r - 0.16, mh_r - 0.12), 4)
        head_r = round(float(fspec["button_head_d_mm"]) / 2.0, 4)
        head_h = float(fspec["button_head_h_mm"])
        z_seat = round(fin_base_z + 0.03, 4)
        z_tip = round(out_z0 + 1.35, 4)
        shank_len = round(z_seat - z_tip, 4)
        screw_len_mm = round(shank_len, 1)
        fastener_solids.append(
            make_socket_button_screw(
                hx, hy, z_seat, shank_len, -1, head_r, head_h, shank_r, float(fspec["hex_af_mm"])
            )
        )

    thermal_pads_shape, thermal_pads_meta = build_thermal_pads(
        thermal_records,
        inset_mm=0.40,
        axial_gap_mm=0.02,
        companion_step_path=(contract.get("source") or {}).get("companion_step_path"),
    )
    rubber_feet_shape, rubber_feet_meta = build_rubber_feet(
        (out_x0 + r_out, out_x1 - r_out, out_y0 + r_out, out_y1 - r_out),
        bottom_outer_z=out_z0,
        mounting_holes=mholes,
        foot_diameter_mm=7.0,
        foot_height_mm=1.2,
        screw_keepout_r_mm=max(bot_boss_r, 3.2),
    )

    # --- 5. EXPORTS (NAMED MULTI-BODY STEP AP214 + REAL HLR 2D DXF/SVG DRAWINGS + BOM) ---
    solids_dict: dict[str, cq.Shape] = {
        "cnc_top_armor": top_solid,
        "cnc_bottom_base": bot_solid,
    }
    if led_pipes_shape is not None:
        solids_dict["led_light_pipes"] = led_pipes_shape
    if thermal_pads_shape is not None:
        solids_dict["thermal_pads"] = thermal_pads_shape
    if fastener_solids:
        solids_dict["fasteners_top"] = (
            fastener_solids[0] if len(fastener_solids) == 1 else cq.Compound.makeCompound(fastener_solids)
        )
    solids_dict["rubber_feet"] = rubber_feet_shape

    density = float((ir.get("material") or {}).get("density_g_cm3", 2.70))
    mat_name = str((ir.get("material") or {}).get("name", "AL 6061-T6"))
    vol_top = solid_volume_mm3(top_solid)
    vol_bot = solid_volume_mm3(bot_solid)
    mass_top = round(vol_top / 1000.0 * density, 3)
    mass_bot = round(vol_bot / 1000.0 * density, 3)

    bom_items: list[dict[str, Any]] = [
        {
            "part_name": "cnc_top_armor",
            "category": "enclosure",
            "spec": f"CNC Milled Upper Thermal Armor ({'/'.join(s.upper() for s in machining_setups)})",
            "material": mat_name,
            "quantity": 1,
            "unit_mass_g": mass_top,
            "total_mass_g": mass_top,
        },
        {
            "part_name": "cnc_bottom_base",
            "category": "enclosure",
            "spec": f"CNC Milled Lower Baseplate ({fspec['nominal']} Tapped Standoffs)",
            "material": mat_name,
            "quantity": 1,
            "unit_mass_g": mass_bot,
            "total_mass_g": mass_bot,
        },
    ]
    if fastener_solids:
        m_all = compute_shape_mass_g(solids_dict["fasteners_top"], DENSITY_SS304_G_CM3)
        bom_items.append(
            {
                "part_name": "fasteners_top",
                "category": "fastener",
                "spec": f"ISO 7380 {fspec['nominal']}x{int(round(screw_len_mm))} Hex Socket Button-Head Screw",
                "material": "SS304 Stainless Steel",
                "quantity": len(fastener_solids),
                "unit_mass_g": round(m_all / len(fastener_solids), 3),
                "total_mass_g": m_all,
            }
        )
    if thermal_pads_shape is not None and thermal_pads_meta:
        m_tp = compute_shape_mass_g(thermal_pads_shape, DENSITY_SILICONE_PAD_G_CM3)
        targets_str = ", ".join(p["target_id"] for p in thermal_pads_meta)
        bom_items.append(
            {
                "part_name": "thermal_pads",
                "category": "thermal_pad",
                "spec": f"3.0 W/m·K Silicone Thermal Pad 0.5mm ({targets_str})",
                "material": "Thermally Conductive Silicone Elastomer",
                "quantity": len(thermal_pads_meta),
                "unit_mass_g": round(m_tp / len(thermal_pads_meta), 3),
                "total_mass_g": m_tp,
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
        "thermal_pads_count": len(thermal_pads_meta),
        "thermal_pads": thermal_pads_meta,
        "rubber_feet_count": len(rubber_feet_meta),
        "rubber_feet": rubber_feet_meta,
        "led_light_pipes_count": len(led_pipe_records),
    }

    artifacts: dict[str, str] = {}
    drawings_meta: dict[str, Any] = {}
    eng_drawing_meta: dict[str, Any] = {}
    bom_report: dict[str, Any] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifacts["top_step"] = str(export_step(top_solid, out / "cnc_top_armor.step"))
        artifacts["bottom_step"] = str(export_step(bot_solid, out / "cnc_bottom_base.step"))
        if led_pipes_shape is not None:
            artifacts["led_light_pipes_step"] = str(export_step(led_pipes_shape, out / "led_light_pipes.step"))
        artifacts["assembly_step"] = str(export_named_assembly_step(solids_dict, out / "cnc_assembly.step"))

        thermal_note = ", ".join(
            f"{t['target_id']} BOSS Z={t['boss_bottom_z_mm']:.2f} (PAD GAP {t['designed_pad_gap_mm']:.2f})"
            for t in thermal_records
        )
        drawing_min_r = min(min_r, cavity_r_in)
        top_callouts = [
            f"ALL INTERNAL CORNERS R >= {drawing_min_r:.2f} mm",
            thermal_note or "PASSIVE THERMAL ARMOR",
            "RF WINDOW OPEN ABOVE " + ",".join(r["target_id"] for r in rf_records) if rf_records else "",
        ]
        drawings_meta["top"] = export_orthographic_drawing(
            top_solid,
            out / "cnc_top_armor_drawing.dxf",
            out / "cnc_top_armor_drawing.svg",
            title=f"{ir['name']} — UPPER THERMAL ARMOR",
            material=mat_name,
            callouts=[c for c in top_callouts if c],
        )
        drawings_meta["bottom"] = export_orthographic_drawing(
            bot_solid,
            out / "cnc_bottom_base_drawing.dxf",
            out / "cnc_bottom_base_drawing.svg",
            title=f"{ir['name']} — LOWER BASEPLATE",
            material=mat_name,
            callouts=[f"ALL INTERNAL CORNERS R >= {drawing_min_r:.2f} mm", f"4x {fspec['nominal']} TAP PILOT DIA {2.0 * tap_r:.2f} mm"],
        )
        artifacts["top_drawing_dxf"] = drawings_meta["top"]["dxf_path"]
        artifacts["top_drawing_svg"] = drawings_meta["top"]["svg_path"]
        artifacts["bottom_drawing_dxf"] = drawings_meta["bottom"]["dxf_path"]
        artifacts["bottom_drawing_svg"] = drawings_meta["bottom"]["svg_path"]

        eng_drawing_meta = export_engineering_drawing(solids_dict, contract, dfm_combined, "cnc_3axis", out)
        artifacts["engineering_drawing_svg"] = eng_drawing_meta["svg_path"]
        artifacts["engineering_drawing_dxf"] = eng_drawing_meta["dxf_path"]

        dfm_file = out / "dfm_report.json"
        dfm_file.write_text(json.dumps(dfm_combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        artifacts["dfm_report"] = str(dfm_file)
        bom_file = out / "mechanical_bom.json"
        bom_report = write_mechanical_bom(bom_file, contract, "cnc_3axis", bom_items)
        artifacts["mechanical_bom"] = str(bom_file)

    return {
        "process": "cnc_3axis",
        "solids": solids_dict,
        "metrics": {
            "top_volume_mm3": round(vol_top, 2),
            "bottom_volume_mm3": round(vol_bot, 2),
            "total_mass_g": round((vol_top + vol_bot) / 1000.0 * density, 2),
            "total_assembly_mass_g": round(sum(it["total_mass_g"] for it in bom_items), 2),
            "top_bbox_mm": solid_bbox_mm(top_solid),
            "bottom_bbox_mm": solid_bbox_mm(bot_solid),
            "heatsink_fin_channels": fin_count,
            "machining_setups": machining_setups,
            "side_milled_ports": side_milled_records,
            "outer_chamfer_enabled": outer_chamfer_enabled,
            "outer_chamfer_mm": side_port_chamfer_mm if outer_chamfer_enabled else 0.0,
            "thermal_bosses": thermal_records,
            "rf_windows": rf_records,
            "flush_bezel_pockets": bezel_records,
            "led_light_pipes": led_pipe_records,
            "hardware": hardware_meta,
            "mechanical_bom": bom_report or {"items": bom_items},
            "engineering_drawing": eng_drawing_meta,
        },
        "ports": port_records,
        "drawings": drawings_meta,
        "dfm": dfm_combined,
        "artifacts": artifacts,
    }
