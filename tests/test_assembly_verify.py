"""Positive & negative OpenCASCADE B-Rep Electromechanical Assembly Verification tests."""

from __future__ import annotations

import cadquery as cq

from ai_mcad.assembly_verify import verify_assembly
from ai_mcad.geometry import make_box
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.processes.print3d import build_print3d_enclosure
from ai_mcad.processes.sheet_metal import build_sheet_metal_enclosure


def test_all_three_processes_zero_interference_positive(rpi5_contract):
    for proc, builder in (
        ("fdm_3d_print", build_print3d_enclosure),
        ("cnc_3axis", build_cnc_enclosure),
        ("sheet_metal", build_sheet_metal_enclosure),
    ):
        ir = propose_enclosure_ir(rpi5_contract, proc)
        res = builder(rpi5_contract, ir)
        ver = verify_assembly(rpi5_contract, res["solids"], ir=ir)
        assert ver["passed"] is True, f"{proc} failed verification: {ver}"
        assert ver["interference_volume_mm3"] == 0.0
        assert ver["self_interference_volume_mm3"] == 0.0
        assert ver["pcb_component_count_checked"] == rpi5_contract["board"]["component_count"]
        assert ver["pcb_component_count_checked"] >= 75
        assert ver["mounting_coaxiality"]["passed"] is True
        assert ver["mounting_coaxiality"]["max_eccentricity_mm"] <= 0.01
        assert ver["port_clearances"]["passed"] is True
        internal_ports = {
            p["port_id"]: p
            for p in ver["port_clearances"]["ports"]
            if p.get("style") == "internal_clearance"
        }
        assert {"J_FAN", "J_UART"}.issubset(internal_ports.keys())
        for ip in internal_ports.values():
            assert ip["passed"] is True
            assert ip["corridor_blocked_mm3"] == 0.0
        if ver["companion_step_verification"] is not None:
            assert ver["companion_step_verification"]["passed"] is True
            assert ver["companion_step_verification"]["interference_volume_mm3"] == 0.0
        if proc == "cnc_3axis":
            gaps = {t["target_id"]: t["measured_gap_mm"] for t in ver["thermal_pad_gaps"]["interfaces"]}
            assert abs(gaps["U_SOC"] - 0.5) <= 0.02
            assert abs(gaps["U_DRAM"] - 0.5) <= 0.02
            assert ver["rf_keepout"]["passed"] is True
        if proc == "sheet_metal":
            assert ver["rf_keepout"]["passed"] is True


def test_assembly_verifier_catches_injected_collision_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, ir)
    # Inject a solid peg colliding directly into U_SOC (X=[23.5,42.5], Y=[21.4,40.4], Z=[1.6,3.6])
    intruder = make_box(30.0, 36.0, 28.0, 34.0, 2.0, 10.0)  # overlaps U_SOC by 6*6*1.6 = 57.6 mm^3
    bad_solids = {
        "bottom_shell": res["solids"]["bottom_shell"],
        "top_shell": res["solids"]["top_shell"].fuse(intruder),
    }
    ver = verify_assembly(rpi5_contract, bad_solids, ir=ir, companion_step_path="")
    assert ver["passed"] is False
    assert ver["interference_volume_mm3"] >= 50.0
    colliding_ids = {c["pcb_part"] for c in ver["collisions"]}
    assert "U_SOC" in colliding_ids


def test_assembly_verifier_catches_bad_thermal_gap_and_rf_blockage_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    # Force U_SOC thermal gap to 2.2 mm instead of 0.5 mm (still passes IR, fails gap verification when expected is 0.5)
    res = build_cnc_enclosure(rpi5_contract, ir)
    # Plug the U_WIFI RF window with an aluminum plate & inject a bad expected thermal gap
    wifi_cover = make_box(9.0, 21.0, 37.0, 48.0, 18.4, 21.4)
    bad_solids = {
        "cnc_top_armor": res["solids"]["cnc_top_armor"].fuse(wifi_cover),
        "cnc_bottom_base": res["solids"]["cnc_bottom_base"],
    }
    bad_ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    bad_ir["thermal_interfaces"][0]["thermal_pad_gap_mm"] = 1.5  # actual boss has 0.5 mm -> mismatch!
    ver = verify_assembly(rpi5_contract, bad_solids, ir=bad_ir, companion_step_path="")
    assert ver["passed"] is False
    assert ver["rf_keepout"]["passed"] is False
    assert ver["rf_keepout"]["zones"][0]["obstruction_volume_mm3"] > 100.0
    assert ver["thermal_pad_gaps"]["passed"] is False


def test_assembly_verifier_catches_misaligned_mounting_hole_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res = build_cnc_enclosure(rpi5_contract, ir)
    # Shift entire enclosure by +0.6 mm in X -> mounting hole coaxiality MUST FAIL (> 0.05 mm)
    shifted = {
        k: v.translate(cq.Vector(0.6, 0.0, 0.0))
        for k, v in res["solids"].items()
    }
    ver = verify_assembly(rpi5_contract, shifted, ir=ir, companion_step_path="")
    assert ver["passed"] is False
    assert ver["mounting_coaxiality"]["passed"] is False
    assert ver["mounting_coaxiality"]["max_eccentricity_mm"] >= 0.55


def test_assembly_verifier_catches_internal_harness_plug_blockage_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res = build_cnc_enclosure(rpi5_contract, ir)
    j_fan = next(p for p in rpi5_contract["ports"] if p["id"] == "J_FAN")
    bb = j_fan["bbox_mm"]
    # Place an overhanging rib +1.5 mm above J_FAN: clears J_FAN body itself (0 PCB collision)
    # but blocks the +4.5 mm internal JST-SH plug mating clearance zone!
    blocker = make_box(bb["xmin"], bb["xmax"], bb["ymin"], bb["ymax"], bb["zmax"] + 1.5, bb["zmax"] + 3.5)
    bad_solids = {
        "cnc_top_armor": res["solids"]["cnc_top_armor"].fuse(blocker),
        "cnc_bottom_base": res["solids"]["cnc_bottom_base"],
    }
    ver = verify_assembly(rpi5_contract, bad_solids, ir=ir, companion_step_path="")
    assert ver["interference_volume_mm3"] == 0.0
    assert ver["passed"] is False
    assert ver["port_clearances"]["passed"] is False
    fan_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "J_FAN")
    assert fan_row["style"] == "internal_clearance"
    assert fan_row["passed"] is False
    assert fan_row["corridor_blocked_mm3"] > 10.0
