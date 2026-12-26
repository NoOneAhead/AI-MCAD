"""Positive E2E and negative (adversarial) DFM tests for 5052 Sheet Metal & K-Factor Unfolding."""

from __future__ import annotations

import copy
import math

import ezdxf
from shapely.geometry import Point, box as sbox

from ai_mcad.dfm.sheet_metal_dfm import audit_sheet_metal_flat_pattern
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.sheet_metal import (
    bend_allowance_mm,
    bend_deduction_mm,
    build_sheet_metal_enclosure,
)


def test_k_factor_bend_allowance_math():
    # Standard 90 deg bend: t=1.0, R_i=1.0, K=0.42
    ba = bend_allowance_mm(90.0, 1.0, 1.0, 0.42)
    bd = bend_deduction_mm(90.0, 1.0, 1.0, 0.42)
    assert math.isclose(ba, (math.pi / 2.0) * 1.42, rel_tol=1e-6)
    assert math.isclose(bd, 4.0 - ba, rel_tol=1e-6)


def test_rpi5_sheet_metal_positive_e2e(rpi5_contract, tmp_path):
    ir = propose_enclosure_ir(rpi5_contract, "sheet_metal")
    res = build_sheet_metal_enclosure(rpi5_contract, ir, tmp_path)

    assert res["dfm"]["passed"] is True
    for part_name in ("sheet_metal_base", "sheet_metal_cover"):
        prep = res["dfm"]["parts"][part_name]
        assert prep["passed"] is True
        checks = {c["rule_id"]: c for c in prep["checks"]}
        assert checks["SM-01"]["passed"]  # R_i/t >= 1.0
        assert checks["SM-02"]["passed"]  # min flange >= 5.0
        assert checks["SM-03"]["passed"]  # hole-to-bend >= 3.0 mm
        assert checks["SM-04"]["passed"]  # corner bend reliefs
        assert checks["SM-05"]["passed"]  # valid non-self-intersecting flat blank
        assert checks["SM-06"]["passed"]  # min feature & web

    # Verify 3D folded STEP + 1:1 laser-cutting DXF flat patterns with bend layers & annotations
    for key in ("base_3d_step", "cover_3d_step", "assembly_3d_step", "base_flat_dxf", "cover_flat_dxf", "base_flat_svg", "cover_flat_svg"):
        assert (tmp_path / res["artifacts"][key]).exists()

    base_dxf = ezdxf.readfile(res["artifacts"]["base_flat_dxf"])
    layer_names = {layer.dxf.name for layer in base_dxf.layers}
    assert {"CUT_OUTER", "CUT_INNER", "BEND_UP", "ANNOTATIONS"}.issubset(layer_names)
    bend_lines = [e for e in base_dxf.modelspace() if e.dxf.layer == "BEND_UP"]
    # >= 4 bends: 4 base walls, or more when a recessed card_slot uses a flush inset bezel tab.
    assert len(bend_lines) >= 4
    texts = [e.dxf.text for e in base_dxf.modelspace() if e.dxftype() == "TEXT"]
    assert any("UP 90.0deg" in t and "K=0.42" in t for t in texts)

    # Verify cover 2D flat pattern & laser DXF contain conformal multi-vertex stadium (USB-C) & trapezoid (Micro-HDMI) holes
    cover_cutouts = {c["id"]: c for c in res["flat_patterns"]["sheet_metal_cover"]["cutouts"]}
    usbc_poly = cover_cutouts["J_USBC"]["polygon"]
    hdmi0_poly = cover_cutouts["J_HDMI0"]["polygon"]
    hdmi1_poly = cover_cutouts["J_HDMI1"]["polygon"]
    assert len(list(usbc_poly.exterior.coords)) - 1 >= 12  # smooth multi-segment stadium
    assert len(list(hdmi0_poly.exterior.coords)) - 1 == 6  # 6-vertex 45° bottom-chamfered trapezoid
    assert len(list(hdmi1_poly.exterior.coords)) - 1 == 6

    cover_dxf = ezdxf.readfile(res["artifacts"]["cover_flat_dxf"])
    inner_polys = [
        e for e in cover_dxf.modelspace()
        if e.dxf.layer == "CUT_INNER" and e.dxftype() == "LWPOLYLINE"
    ]
    vert_counts = [len(list(e.get_points())) for e in inner_polys]
    assert any(vc >= 12 for vc in vert_counts), f"Missing stadium contour in DXF: {vert_counts}"
    assert sum(1 for vc in vert_counts if vc == 7) >= 2, f"Missing trapezoid contours in DXF: {vert_counts}"


def test_sheet_metal_dfm_rejects_sharp_bend_radius_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "sheet_metal")
    res = build_sheet_metal_enclosure(rpi5_contract, ir)
    bad_spec = copy.deepcopy(res["flat_patterns"]["sheet_metal_base"])
    bad_spec["bend_radius_mm"] = 0.3  # R_i / t = 0.3 < 1.0 -> cracking!
    rep = audit_sheet_metal_flat_pattern(bad_spec, "sharp_bend", ir["dfm_policy"])
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["SM-01"]["passed"] is False


def test_sheet_metal_dfm_rejects_hole_too_close_to_bend_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "sheet_metal")
    res = build_sheet_metal_enclosure(rpi5_contract, ir)
    bad_spec = copy.deepcopy(res["flat_patterns"]["sheet_metal_base"])
    # Inject a Ø3 mm hole 0.8 mm away from the West bend zone (violates >= 3.0 mm rule)
    west_bend = bad_spec["bends"][0]
    bx_max = west_bend["bend_zone_polygon"].bounds[2]
    bad_spec["cutouts"].append(
        {
            "id": "BAD_NEAR_BEND_HOLE",
            "kind": "circle",
            "cx": bx_max + 2.3,  # radius 1.5 -> edge distance 0.8 mm < 3.0 mm
            "cy": 25.0,
            "radius": 1.5,
            "polygon": Point(bx_max + 2.3, 25.0).buffer(1.5),
            "open_edge_notch": False,
        }
    )
    rep = audit_sheet_metal_flat_pattern(bad_spec, "hole_near_bend", ir["dfm_policy"])
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["SM-03"]["passed"] is False
    assert checks["SM-03"]["measured"] < 1.0


def test_sheet_metal_dfm_rejects_missing_bend_relief_and_short_flange_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "sheet_metal")
    res = build_sheet_metal_enclosure(rpi5_contract, ir)
    bad_spec = copy.deepcopy(res["flat_patterns"]["sheet_metal_base"])
    bad_spec["bends"][0]["has_relief"] = False
    bad_spec["bends"][0]["flange_length_mm"] = 2.5  # < 5.0 mm press-brake V-die min
    rep = audit_sheet_metal_flat_pattern(bad_spec, "no_relief_short_flange", ir["dfm_policy"])
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["SM-02"]["passed"] is False
    assert checks["SM-04"]["passed"] is False


def test_sheet_metal_dfm_rejects_overlapping_unfolded_flanges_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "sheet_metal")
    res = build_sheet_metal_enclosure(rpi5_contract, ir)
    bad_spec = copy.deepcopy(res["flat_patterns"]["sheet_metal_base"])
    bad_spec["flange_overlap_detected"] = True
    rep = audit_sheet_metal_flat_pattern(bad_spec, "overlap_flat", ir["dfm_policy"])
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["SM-05"]["passed"] is False
