"""Positive E2E and negative (adversarial) DFM tests for 3-Axis CNC Milling (AL 6061-T6)."""

from __future__ import annotations

import ezdxf

from ai_mcad.dfm.cnc_dfm import audit_cnc_shape
from ai_mcad.geometry import make_box, make_rounded_box
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure


def test_rpi5_cnc_positive_e2e(rpi5_contract, tmp_path):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res = build_cnc_enclosure(rpi5_contract, ir, tmp_path)

    assert res["dfm"]["passed"] is True
    assert len(res["metrics"]["flush_bezel_pockets"]) == 0
    for part_name in ("cnc_top_armor", "cnc_bottom_base"):
        prep = res["dfm"]["parts"][part_name]
        assert prep["passed"] is True
        checks = {c["rule_id"]: c for c in prep["checks"]}
        assert checks["CNC-01"]["passed"]  # R >= 1.5 mm, 0 sharp concave edges
        assert checks["CNC-01"]["measured"] >= 1.5
        assert checks["CNC-02"]["passed"]  # 0 undercuts
        assert checks["CNC-03"]["passed"]  # aspect <= 4.0
        assert checks["CNC-04"]["passed"]  # wall/fin >= 1.0 mm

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
