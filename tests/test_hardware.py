"""Positive & negative tests for mechanical hardware/fasteners B-Rep generation, BOM, and zero-interference gates."""

from __future__ import annotations

import json
from pathlib import Path

import cadquery as cq
import pytest

from ai_mcad.assembly_verify import verify_assembly
from ai_mcad.hardware import select_fastener_spec
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.processes.print3d import build_print3d_enclosure
from ai_mcad.processes.sheet_metal import build_sheet_metal_enclosure


def test_select_fastener_spec_auto_matches_metric_sizes():
    assert select_fastener_spec([{"diameter_mm": 2.2}])["nominal"] == "M2"
    assert select_fastener_spec([{"diameter_mm": 2.75}])["nominal"] == "M2.5"
    assert select_fastener_spec([{"diameter_mm": 3.20}])["nominal"] == "M3"
    assert select_fastener_spec([{"diameter_mm": 4.20}])["nominal"] == "M4"


@pytest.mark.parametrize(
    "proc,builder,expected_fasteners,expected_inserts,expected_standoffs,expected_pads,expected_cats",
    [
        (
            "fdm_3d_print",
            build_print3d_enclosure,
            4,
            4,
            0,
            0,
            {"enclosure", "fastener", "insert", "light_pipe", "rubber_foot"},
        ),
        (
            "cnc_3axis",
            build_cnc_enclosure,
            4,
            0,
            0,
            2,
            {"enclosure", "fastener", "thermal_pad", "light_pipe", "rubber_foot"},
        ),
        (
            "sheet_metal",
            build_sheet_metal_enclosure,
            8,
            0,
            8,
            0,
            {"enclosure", "fastener", "standoff", "rubber_foot"},
        ),
    ],
)
def test_rpi5_hardware_fasteners_bom_and_zero_interference_positive(
    rpi5_contract,
    tmp_path,
    proc,
    builder,
    expected_fasteners,
    expected_inserts,
    expected_standoffs,
    expected_pads,
    expected_cats,
):
    ir = propose_enclosure_ir(rpi5_contract, proc)
    out_dir = tmp_path / proc
    res = builder(rpi5_contract, ir, out_dir)
    assert res["dfm"]["passed"] is True

    ver = verify_assembly(rpi5_contract, res["solids"], ir=ir, companion_step_path="", require_hardware=True)
    assert ver["passed"] is True, f"{proc} hardware verification failed: {ver}"
    assert ver["interference_volume_mm3"] == 0.0
    assert ver["self_interference_volume_mm3"] == 0.0
    assert ver["dfa_insertion"]["passed"] is True

    hw = ver["hardware_parts_present"]
    assert hw["applicable"] is True
    assert hw["passed"] is True
    assert hw["counts"]["fasteners_total"] == expected_fasteners
    assert hw["counts"]["heat_set_inserts"] == expected_inserts
    assert hw["counts"]["pem_standoffs"] == expected_standoffs
    assert hw["counts"]["thermal_pads"] == expected_pads
    assert hw["counts"]["rubber_feet"] == 4

    # Verify mechanical_bom.json schema, categories, positive mass, and exact 1:1 hardware count parity
    bom_path = Path(res["artifacts"]["mechanical_bom"])
    assert bom_path.exists()
    bom = json.loads(bom_path.read_text(encoding="utf-8"))
    assert bom["schema"] == "ai-mcad/mechanical-bom/1.0"
    assert bom["design_sha256"] == rpi5_contract["source"]["design_sha256"]
    assert bom["contract_sha256"] == rpi5_contract["contract_sha256"]
    assert bom["summary"]["hardware_parts_count"] == hw["total_hardware_solids"]
    assert bom["summary"]["total_mass_g"] > 0.0
    cats = {item["category"] for item in bom["items"]}
    assert expected_cats.issubset(cats)
    for item in bom["items"]:
        assert item["quantity"] >= 1
        assert item["unit_mass_g"] > 0.0
        assert item["total_mass_g"] > 0.0
        assert item["spec"] and item["material"]

    # Verify named multi-body STEP assembly exports all solids
    step_key = "assembly_step" if "assembly_step" in res["artifacts"] else "assembly_3d_step"
    step_path = Path(res["artifacts"][step_key])
    assert step_path.exists() and step_path.stat().st_size > 10000
    imp = cq.importers.importStep(str(step_path))
    assert len(imp.solids().vals()) >= 2 + hw["total_hardware_solids"]


def test_stm32_auto_selects_m3_hardware_and_zero_interference_positive(stm32_contract, tmp_path):
    ir = propose_enclosure_ir(stm32_contract, "cnc_3axis")
    res = build_cnc_enclosure(stm32_contract, ir, tmp_path / "stm32_cnc")
    assert res["metrics"]["hardware"]["fastener_nominal"] == "M3"
    ver = verify_assembly(stm32_contract, res["solids"], ir=ir, companion_step_path="", require_hardware=True)
    assert ver["passed"] is True
    assert ver["interference_volume_mm3"] == 0.0
    assert ver["self_interference_volume_mm3"] == 0.0
    assert ver["hardware_parts_present"]["counts"]["fasteners_total"] == 4
    assert ver["hardware_parts_present"]["counts"]["thermal_pads"] == 2
    assert ver["hardware_parts_present"]["counts"]["rubber_feet"] == 4
    assert ver["hardware_parts_present"]["counts"]["led_light_pipes"] == 2
    bom = json.loads(Path(res["artifacts"]["mechanical_bom"]).read_text(encoding="utf-8"))
    fast_item = next(i for i in bom["items"] if i["part_name"] == "fasteners_top")
    assert "M3" in fast_item["spec"]


def test_missing_required_hardware_rejected_negative(rpi5_contract):
    # 1. Partial hardware (missing thermal_pads) automatically rejected
    ir_cnc = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res_cnc = build_cnc_enclosure(rpi5_contract, ir_cnc)
    solids_no_pads = {k: v for k, v in res_cnc["solids"].items() if k != "thermal_pads"}
    ver_no_pads = verify_assembly(rpi5_contract, solids_no_pads, ir=ir_cnc, companion_step_path="")
    assert ver_no_pads["passed"] is False
    assert ver_no_pads["hardware_parts_present"]["passed"] is False
    assert any("thermal_pads" in m for m in ver_no_pads["hardware_parts_present"]["missing"])

    # 2. All hardware stripped with require_hardware=True strictly rejected
    shells_only = {
        "cnc_top_armor": res_cnc["solids"]["cnc_top_armor"],
        "cnc_bottom_base": res_cnc["solids"]["cnc_bottom_base"],
    }
    ver_shells_only = verify_assembly(
        rpi5_contract, shells_only, ir=ir_cnc, companion_step_path="", require_hardware=True
    )
    assert ver_shells_only["passed"] is False
    assert ver_shells_only["hardware_parts_present"]["passed"] is False
    assert any("fasteners" in m for m in ver_shells_only["hardware_parts_present"]["missing"])
    assert any("rubber_feet" in m for m in ver_shells_only["hardware_parts_present"]["missing"])


def test_colliding_fastener_rejected_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, ir)
    bad_solids = dict(res["solids"])
    # Shift top screws +1.0 mm laterally so shanks plow straight into PCB FR4 + shells + brass inserts
    bad_solids["fasteners_top"] = res["solids"]["fasteners_top"].translate(cq.Vector(1.0, 0.0, 0.0))
    ver = verify_assembly(rpi5_contract, bad_solids, ir=ir, companion_step_path="", require_hardware=True)
    assert ver["passed"] is False
    assert ver["interference_volume_mm3"] > 1.0
    assert ver["self_interference_volume_mm3"] > 1.0
    assert any(c["enclosure_part"] == "fasteners_top" for c in ver["collisions"])
