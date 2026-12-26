"""Positive E2E and negative (adversarial) DFM tests for 3-Axis CNC Milling (AL 6061-T6)."""

from __future__ import annotations

import cadquery as cq
import ezdxf
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from ai_mcad.dfm.cnc_dfm import audit_cnc_shape
from ai_mcad.geometry import make_box, make_rounded_box, solid_bbox_mm
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure


def test_rpi5_cnc_positive_e2e(rpi5_contract, tmp_path):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res = build_cnc_enclosure(rpi5_contract, ir, tmp_path)

    assert res["dfm"]["passed"] is True
    assert len(res["metrics"]["flush_bezel_pockets"]) == 0
    assert res["metrics"]["machining_setups"] == ["+z", "-z", "-y"]
    assert res["metrics"]["outer_chamfer_enabled"] is True

    top_prep = res["dfm"]["parts"]["cnc_top_armor"]
    assert top_prep["passed"] is True
    assert top_prep["summary"]["machining_setups"] == ["+z", "-z", "-y"]
    assert top_prep["summary"]["setup_count"] == 3
    top_checks = {c["rule_id"]: c for c in top_prep["checks"]}
    assert top_checks["CNC-01"]["passed"] and top_checks["CNC-01"]["measured"] >= 1.5
    assert top_checks["CNC-02"]["passed"] and top_checks["CNC-02"]["measured"] == 0.0
    assert top_checks["CNC-03"]["passed"]
    assert top_checks["CNC-04"]["passed"]
    assert top_checks["CNC-05"]["passed"] and top_checks["CNC-05"]["measured"] >= 0.40
    assert top_checks["CNC-05"]["details"]["sharp_concave_edge_count"] == 0
    assert top_checks["CNC-05"]["details"]["concave_fillet_count"] >= 16

    bot_prep = res["dfm"]["parts"]["cnc_bottom_base"]
    assert bot_prep["passed"] is True
    bot_checks = {c["rule_id"]: c for c in bot_prep["checks"]}
    assert bot_checks["CNC-01"]["passed"] and bot_checks["CNC-01"]["measured"] >= 1.5
    assert bot_checks["CNC-02"]["passed"] and bot_checks["CNC-02"]["measured"] == 0.0
    assert bot_checks["CNC-03"]["passed"]
    assert bot_checks["CNC-04"]["passed"]

    # B-Rep probe confirms South J_USBC stadium + J_HDMI0/1 45° bottom-chamfered trapezoid faces exist in top armor
    smp_by_id = {p["port_id"]: p for p in res["metrics"]["side_milled_ports"]}
    assert smp_by_id["J_USBC"]["shape"] == "stadium"
    assert smp_by_id["J_HDMI0"]["shape"] == "trapezoid"
    assert smp_by_id["J_HDMI1"]["shape"] == "trapezoid"
    assert smp_by_id["J_HDMI0"]["corner_fillet_mm"] >= 0.40

    hdmi_45_faces = 0
    exp = TopExp_Explorer(res["solids"]["cnc_top_armor"].wrapped, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(f, True)
        if surf.GetType() == GeomAbs_Plane:
            d = surf.Plane().Axis().Direction()
            if abs(d.Y()) < 0.05 and abs(d.X()) > 0.65 and abs(d.Z()) > 0.65 and abs(abs(d.X()) - abs(d.Z())) < 0.05:
                fbb = solid_bbox_mm(cq.Shape.cast(f))
                if fbb["ymax"] <= 0.0 and 19.5 <= fbb["xmin"] <= 38.0 and fbb["zmin"] >= 1.5:
                    hdmi_45_faces += 1
        exp.Next()
    assert hdmi_45_faces >= 4, f"Expected >= 4 45-deg bottom chamfer faces on J_HDMI0/1, got {hdmi_45_faces}"

    # Verify thermal bosses & RF window metadata
    tb_map = {t["target_id"]: t for t in res["metrics"]["thermal_bosses"]}
    assert set(tb_map.keys()) == {"U_SOC", "U_DRAM"}
    assert tb_map["U_SOC"]["designed_pad_gap_mm"] == 0.5
    assert tb_map["U_DRAM"]["designed_pad_gap_mm"] == 0.5
    assert res["metrics"]["rf_windows"][0]["target_id"] == "U_WIFI"

    # Verify STEP AP214 + real HLR 2D DXF & SVG engineering drawings
    for key in ("top_step", "bottom_step", "assembly_step", "top_drawing_dxf", "top_drawing_svg", "bottom_drawing_dxf", "bottom_drawing_svg"):
        assert (tmp_path / res["artifacts"][key]).exists()

    doc = ezdxf.readfile(res["artifacts"]["top_drawing_dxf"])
    assert "VISIBLE" in doc.layers and "HIDDEN" in doc.layers
    assert len(list(doc.modelspace())) > 100


def test_cnc_dfm_rejects_sharp_internal_corner_negative():
    # Rectangular pocket with unfilleted 90° sharp internal corners (R = 0.0 mm) must FAIL CNC-01
    block = make_box(0, 40, 0, 40, 0, 12).cut(make_box(6, 34, 6, 34, 4, 15))
    rep = audit_cnc_shape(block, "sharp_pocket", {"min_internal_corner_radius_mm": 1.5, "max_cavity_aspect_ratio": 4.0})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["CNC-01"]["passed"] is False
    assert checks["CNC-01"]["details"]["sharp_concave_edge_count"] == 4


def test_cnc_dfm_rejects_undersized_fillet_radius_negative():
    # Internal pocket filleted with R = 0.6 mm (< 1.5 mm endmill limit) must FAIL CNC-01
    block = make_box(0, 40, 0, 40, 0, 12).cut(make_rounded_box(6, 34, 6, 34, 4, 15, radius=0.6))
    rep = audit_cnc_shape(block, "small_radius_pocket", {"min_internal_corner_radius_mm": 1.5, "max_cavity_aspect_ratio": 4.0})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["CNC-01"]["passed"] is False
    assert checks["CNC-01"]["measured"] < 0.7


def test_cnc_dfm_rejects_3axis_undercut_tslot_negative():
    # T-slot cavity: narrow upper opening (width 8) over wide trapped lower chamber (width 18) -> 3-axis undercut!
    block = make_box(0, 40, 0, 40, 0, 16)
    neck = make_rounded_box(16, 24, 6, 34, 8, 18, radius=1.6)
    chamber = make_rounded_box(11, 29, 6, 34, 3, 9, radius=1.6)
    tslot = block.cut(neck).cut(chamber)
    rep = audit_cnc_shape(tslot, "tslot_undercut", {"min_internal_corner_radius_mm": 1.5, "forbid_3axis_undercuts": True})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["CNC-02"]["passed"] is False
    assert checks["CNC-02"]["measured"] > 50.0


def test_cnc_dfm_rejects_deep_narrow_slot_aspect_negative():
    # Deep narrow blind slot: 2.0 mm wide x 14.0 mm deep -> aspect ratio 7.0 (> 4.0) must FAIL CNC-03
    block = make_box(0, 40, 0, 40, 0, 18)
    deep_slot = make_rounded_box(19, 21, 8, 32, 4, 20, radius=0.95)
    part = block.cut(deep_slot)
    rep = audit_cnc_shape(part, "deep_slot", {"min_internal_corner_radius_mm": 0.5, "max_cavity_aspect_ratio": 4.0})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["CNC-03"]["passed"] is False
    assert checks["CNC-03"]["measured"] >= 6.5


def test_cnc_dfm_rejects_sharp_side_milled_corner_and_undeclared_side_hole_negative():
    # Hollow box with a closed rectangular hole punched through the South (-Y) wall (4 sharp R=0 corners!)
    shell = make_box(0, 40, 0, 20, 0, 14).cut(make_rounded_box(3, 37, 3, 17, -1, 11, radius=1.6))
    sharp_south_hole = make_box(12, 26, -1, 5, 3, 8)
    part_with_sharp_hole = shell.cut(sharp_south_hole)

    # 1. Under pure 2-setup 3-axis (["+z", "-z"], NO "-y"), a closed South hole MUST fail CNC-02 as an undercut!
    rep_3axis = audit_cnc_shape(
        part_with_sharp_hole,
        "undeclared_side_hole",
        {
            "machining_setups": ["+z", "-z"],
            "min_internal_corner_radius_mm": 1.5,
            "forbid_3axis_undercuts": True,
        },
    )
    ch_3axis = {c["rule_id"]: c for c in rep_3axis["checks"]}
    assert rep_3axis["passed"] is False
    assert ch_3axis["CNC-02"]["passed"] is False
    assert ch_3axis["CNC-02"]["measured"] > 50.0
    assert "CNC-05" not in ch_3axis

    # 2. Under 3+2 setups (["+z", "-z", "-y"]), CNC-02 sees tool access from -Y,
    #    but the unfilleted R=0 corners inside the South hole MUST be caught and blocked by CNC-05!
    rep_3plus2 = audit_cnc_shape(
        part_with_sharp_hole,
        "sharp_side_milled_hole",
        {
            "machining_setups": ["+z", "-z", "-y"],
            "min_internal_corner_radius_mm": 1.5,
            "side_milling_min_corner_radius_mm": 0.40,
            "forbid_3axis_undercuts": True,
        },
    )
    ch_3plus2 = {c["rule_id"]: c for c in rep_3plus2["checks"]}
    assert rep_3plus2["passed"] is False
    assert ch_3plus2["CNC-02"]["passed"] is True
    assert ch_3plus2["CNC-05"]["passed"] is False
    assert ch_3plus2["CNC-05"]["details"]["sharp_concave_edge_count"] == 4
    assert ch_3plus2["CNC-05"]["measured"] == 0.0
