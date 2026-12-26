"""Positive & negative OpenCASCADE B-Rep Electromechanical Assembly Verification tests."""

from __future__ import annotations

import copy

import cadquery as cq

from ai_mcad.assembly_verify import audit_cable_overmold, verify_assembly, verify_dfa_insertion
from ai_mcad.contract import compute_contract_sha256
from ai_mcad.geometry import build_pcb_brep, make_box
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
        assert ver["port_clearances"]["recess_limit_mm"] == [-1.5, 1.2]
        assert ver["port_clearances"]["opening_top_gap_limit_mm"] == [0.15, 1.25]
        external_ports = [
            p for p in ver["port_clearances"]["ports"]
            if "recess_depth_mm" in p
        ]
        # All 7 RPi5 shielded_io & card_slot ports must be measured and flush within [-1.5, 1.2] mm.
        assert {p["port_id"] for p in external_ports} == {
            "J_ETH", "J_USB2", "J_USB3", "J_USBC", "J_HDMI0", "J_HDMI1", "J_SD"
        }
        for ep in external_ports:
            assert ep["recess_depth_mm"] is not None, f"{proc} {ep['port_id']} missing recess_depth_mm"
            assert -1.5 <= ep["recess_depth_mm"] <= 1.2, (
                f"{proc} {ep['port_id']} recess_depth_mm={ep['recess_depth_mm']} out of [-1.5, 1.2]"
            )
            assert ep["recess_passed"] is True
        shielded_ports = [
            p for p in ver["port_clearances"]["ports"]
            if "opening_top_gap_mm" in p
        ]
        assert {p["port_id"] for p in shielded_ports} == {
            "J_ETH", "J_USB2", "J_USB3", "J_USBC", "J_HDMI0", "J_HDMI1"
        }
        for sp in shielded_ports:
            assert sp["opening_top_gap_mm"] is not None, f"{proc} {sp['port_id']} missing opening_top_gap_mm"
            assert 0.15 <= sp["opening_top_gap_mm"] <= 1.25, (
                f"{proc} {sp['port_id']} opening_top_gap_mm={sp['opening_top_gap_mm']} out of [0.15, 1.25]"
            )
            assert sp["opening_top_gap_passed"] is True
        by_pid = {p["port_id"]: p for p in ver["port_clearances"]["ports"]}
        assert by_pid["J_USBC"]["opening_profile_shape"] == "stadium"
        assert by_pid["J_HDMI0"]["opening_profile_shape"] == "trapezoid"
        assert by_pid["J_HDMI1"]["opening_profile_shape"] == "trapezoid"
        assert by_pid["J_ETH"]["opening_profile_shape"] == "rect"
        internal_ports = {
            p["port_id"]: p
            for p in ver["port_clearances"]["ports"]
            if p.get("style") == "internal_clearance"
        }
        assert {"J_FAN", "J_UART"}.issubset(internal_ports.keys())
        for ip in internal_ports.values():
            assert ip["passed"] is True
            assert ip["corridor_blocked_mm3"] == 0.0
        sw_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "SW_PWR")
        assert sw_row["actuation_direction"] == "west"
        assert sw_row["actuation_axis_matched"] is True
        assert sw_row["passed"] is True
        if proc == "fdm_3d_print":
            assert sw_row["style"] == "cantilever_button"
            assert sw_row["plunger_face_gap_mm"] is not None
            assert 0.05 <= sw_row["plunger_face_gap_mm"] <= 1.0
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


def test_assembly_verifier_catches_deeply_recessed_port_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, ir)
    j_eth = next(p for p in rpi5_contract["ports"] if p["id"] == "J_ETH")
    bb = j_eth["bbox_mm"]
    enc_xmax = res["metrics"]["bottom_bbox_mm"]["xmax"]
    split_z = float(ir["enclosure"]["split_z_mm"])
    lip_h = float(ir["enclosure"].get("interlock_lip_height_mm", 1.2))
    # Thicken the outer East wall around J_ETH by +3.0 mm (clearing adjacent J_USB3) while keeping its cutout clear:
    # 0 PCB collision, 0 self collision, 0 corridor blockage, yet J_ETH sits > 2.5 mm deep (> 1.2 mm gate!).
    pad_y0 = bb["ymin"] - 3.0
    pad_y1 = bb["ymax"] + 2.4
    pad_bot = make_box(enc_xmax - 0.1, enc_xmax + 3.0, pad_y0, pad_y1, 0.2, split_z - 0.1)
    pad_top = make_box(enc_xmax - 0.1, enc_xmax + 3.0, pad_y0, pad_y1, split_z + lip_h + 0.2, bb["zmax"] + 3.0)
    eth_hole = make_box(enc_xmax - 0.5, enc_xmax + 3.6, bb["ymin"] - 0.65, bb["ymax"] + 0.65, bb["zmin"] - 0.4, bb["zmax"] + 0.65)
    bad_solids = {
        "bottom_shell": res["solids"]["bottom_shell"].fuse(pad_bot).cut(eth_hole),
        "top_shell": res["solids"]["top_shell"].fuse(pad_top).cut(eth_hole),
    }
    ver = verify_assembly(rpi5_contract, bad_solids, ir=ir, companion_step_path="")
    assert ver["interference_volume_mm3"] == 0.0
    assert ver["self_interference_volume_mm3"] == 0.0
    eth_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "J_ETH")
    assert eth_row["corridor_blocked_mm3"] == 0.0
    assert eth_row["recess_depth_mm"] is not None and eth_row["recess_depth_mm"] > 2.5
    assert eth_row["recess_passed"] is False
    assert eth_row["passed"] is False
    assert ver["port_clearances"]["passed"] is False
    assert ver["passed"] is False


def test_assembly_verifier_catches_tall_port_opening_gap_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, ir)
    j_usbc = next(p for p in rpi5_contract["ports"] if p["id"] == "J_USBC")
    bb = j_usbc["bbox_mm"]
    # Carve the J_USBC through-window 3.5 mm taller straight through the south wall:
    # 0 PCB collision, 0 self collision, 0 corridor blockage, flush recess_depth_mm,
    # yet huge 3.5+ mm void above the connector MUST fail opening_top_gap_mm gate!
    tall_cut = make_box(
        bb["xmin"] - 0.65,
        bb["xmax"] + 0.65,
        -5.0,
        1.0,
        bb["zmax"],
        bb["zmax"] + 3.6,
    )
    bad_solids = {
        "bottom_shell": res["solids"]["bottom_shell"].cut(tall_cut),
        "top_shell": res["solids"]["top_shell"].cut(tall_cut),
    }
    ver = verify_assembly(rpi5_contract, bad_solids, ir=ir, companion_step_path="")
    assert ver["interference_volume_mm3"] == 0.0
    assert ver["self_interference_volume_mm3"] == 0.0
    usbc_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "J_USBC")
    assert usbc_row["corridor_blocked_mm3"] == 0.0
    assert usbc_row["recess_passed"] is True
    assert usbc_row["opening_top_gap_mm"] is not None and usbc_row["opening_top_gap_mm"] > 3.4
    assert usbc_row["opening_top_gap_passed"] is False
    assert usbc_row["passed"] is False
    assert ver["port_clearances"]["passed"] is False
    assert ver["passed"] is False


def test_right_angle_button_cantilever_actuation_axis_positive(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    sw_ir = next(p for p in ir["ports"] if p["port_id"] == "SW_PWR")
    assert sw_ir["direction"] == "west"
    assert sw_ir["style"] == "cantilever_button"

    res = build_print3d_enclosure(rpi5_contract, ir)
    ver = verify_assembly(rpi5_contract, res["solids"], ir=ir, companion_step_path="")
    assert ver["passed"] is True
    assert ver["interference_volume_mm3"] == 0.0
    sw_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "SW_PWR")
    assert sw_row["direction"] == "west"
    assert sw_row["style"] == "cantilever_button"
    assert sw_row["actuation_direction"] == "west"
    assert sw_row["actuation_axis_matched"] is True
    assert sw_row["plunger_face_gap_mm"] is not None
    assert abs(sw_row["plunger_face_gap_mm"] - 0.35) <= 0.02
    assert sw_row["corridor_blocked_mm3"] == 0.0
    assert sw_row["passed"] is True


def test_vertical_button_forced_side_cantilever_rejected_negative(rpi5_contract):
    # Convert SW_PWR into a vertical +z top-actuated tactile switch in a resealed contract
    vert_contract = copy.deepcopy(rpi5_contract)
    for p in vert_contract["ports"]:
        if p["id"] == "SW_PWR":
            p["actuation_axis_local"] = "+z"
            p["actuation_direction"] = "top"
            p["direction"] = "top"
    vert_contract["ports_by_direction"]["west"] = [
        pid for pid in vert_contract["ports_by_direction"]["west"] if pid != "SW_PWR"
    ]
    vert_contract["ports_by_direction"]["top"] = sorted(
        vert_contract["ports_by_direction"]["top"] + ["SW_PWR"]
    )
    vert_contract["contract_sha256"] = compute_contract_sha256(vert_contract)

    # First verify propose_enclosure_ir refuses cantilever_button for a vertical +z switch
    safe_ir = propose_enclosure_ir(vert_contract, "fdm_3d_print")
    safe_sw = next(p for p in safe_ir["ports"] if p["port_id"] == "SW_PWR")
    assert safe_sw["direction"] == "top"
    assert safe_sw["style"] == "cutout"

    # Now force a West-wall cantilever_button onto the vertical +z switch and verify the gate blocks it!
    valid_ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, valid_ir)
    forced_ir = copy.deepcopy(valid_ir)
    forced_ir["contract_ref"]["contract_sha256"] = vert_contract["contract_sha256"]
    sw_pir = next(p for p in forced_ir["ports"] if p["port_id"] == "SW_PWR")
    sw_pir["direction"] = "west"
    sw_pir["style"] = "cantilever_button"

    ver = verify_assembly(vert_contract, res["solids"], ir=forced_ir, companion_step_path="")
    assert ver["passed"] is False
    assert ver["port_clearances"]["passed"] is False
    sw_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "SW_PWR")
    assert sw_row["direction"] == "west"
    assert sw_row["style"] == "cantilever_button"
    assert sw_row["actuation_direction"] == "top"
    assert sw_row["actuation_axis_matched"] is False
    assert sw_row["plunger_face_gap_mm"] is None
    assert sw_row["passed"] is False


def test_cantilever_button_missing_frontal_plunger_rejected_negative(rpi5_contract):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, ir)
    sw = next(p for p in rpi5_contract["ports"] if p["id"] == "SW_PWR")
    bb = sw["bbox_mm"]
    # Trim off the inward plunger directly ahead of SW_PWR while keeping the outer beam intact
    trim = make_box(bb["xmin"] - 1.05, bb["xmin"] - 0.01, bb["ymin"] - 2.0, bb["ymax"] + 2.0, bb["zmin"], bb["zmax"] + 2.0)
    bad_solids = {
        "bottom_shell": res["solids"]["bottom_shell"],
        "top_shell": res["solids"]["top_shell"].cut(trim),
    }
    ver = verify_assembly(rpi5_contract, bad_solids, ir=ir, companion_step_path="")
    assert ver["interference_volume_mm3"] == 0.0
    sw_row = next(r for r in ver["port_clearances"]["ports"] if r["port_id"] == "SW_PWR")
    assert sw_row["actuation_direction"] == "west"
    assert sw_row["actuation_axis_matched"] is True
    assert sw_row["plunger_face_gap_mm"] is None
    assert sw_row["passed"] is False
    assert ver["port_clearances"]["passed"] is False
    assert ver["passed"] is False


def test_dfa_insertion_positive_and_cable_overmold_audit(rpi5_contract):
    # 1. RPi5 3+2 CNC top armor must pass genuine DFA insertion via slide_and_drop (0.0 mm³ every pose)
    ir_cnc = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res_cnc = build_cnc_enclosure(rpi5_contract, ir_cnc)
    ver_cnc = verify_assembly(rpi5_contract, res_cnc["solids"], ir=ir_cnc, companion_step_path="")
    assert ver_cnc["passed"] is True
    assert ver_cnc["dfa_insertion"]["passed"] is True
    shells = {s["part"]: s for s in ver_cnc["dfa_insertion"]["shells"]}
    assert shells["cnc_top_armor"]["insertable"] is True
    assert shells["cnc_top_armor"]["insertion_mode"] in ("vertical_drop", "slide_and_drop", "tilted_slide_in")
    assert shells["cnc_top_armor"]["max_interference_mm3"] == 0.0
    assert shells["cnc_bottom_base"]["insertable"] is True
    assert shells["led_light_pipes"]["insertable"] is True

    # 2. Cable overmold audit must honestly classify all 6 RPi5 shielded I/O ports
    co = ver_cnc["cable_overmold_audit"]
    assert co["ports_audited"] == 6
    assert co["blocked_count"] == 0
    assert co["clear_count"] == 3  # East RJ45 + 2x USB-A protruding flush
    assert co["slim_boot_advisory_count"] == 3  # South USB-C + 2x Micro-HDMI tight conformal bezel
    by_pid = {r["port_id"]: r for r in co["ports"]}
    assert by_pid["J_ETH"]["status"] == "clear"
    assert by_pid["J_USBC"]["status"] == "slim_boot_advisory"
    assert by_pid["J_USBC"]["effective_insertion_mm"] >= by_pid["J_USBC"]["min_effective_engagement_mm"]

    # 3. RPi5 3D print bottom_shell must pass real angled tilted_slide_in (J_SD West engagement)
    ir_p3 = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res_p3 = build_print3d_enclosure(rpi5_contract, ir_p3)
    ver_p3 = verify_assembly(rpi5_contract, res_p3["solids"], ir=ir_p3, companion_step_path="")
    assert ver_p3["dfa_insertion"]["passed"] is True
    p3_shells = {s["part"]: s for s in ver_p3["dfa_insertion"]["shells"]}
    assert p3_shells["bottom_shell"]["insertion_mode"] == "tilted_slide_in"
    assert p3_shells["bottom_shell"]["tilt_deg"] > 0.0


def test_dfa_insertion_rejects_opposing_closed_walls_trapped_pcb_negative():
    # Minimal synthetic PCB (40x30x1.6 mm) with deep protruding connectors (+3.0 mm) on BOTH East and West edges
    synth_contract = {
        "source": {"board_name": "synthetic-trapped-dfa-test", "design_sha256": "0" * 64},
        "contract_sha256": "1" * 64,
        "board": {"width_mm": 40.0, "height_mm": 30.0, "thickness_mm": 1.6, "component_count": 2},
        "mounting_holes": [],
        "components": [
            {
                "id": "J_WEST",
                "bbox_mm": {"xmin": -3.0, "xmax": 4.0, "ymin": 10.0, "ymax": 20.0, "zmin": 1.6, "zmax": 6.0},
            },
            {
                "id": "J_EAST",
                "bbox_mm": {"xmin": 36.0, "xmax": 43.0, "ymin": 10.0, "ymax": 20.0, "zmin": 1.6, "zmax": 6.0},
            },
        ],
        "ports": [],
        "rf_keepouts": [],
    }
    pcb = build_pcb_brep(synth_contract)

    # Build a single rigid unibody top cover with closed holes on BOTH West and East walls
    # (0.0 mm³ static collision, yet physically impossible to drop, slide, or tilt-insert the PCB!)
    outer = make_box(-2.5, 42.5, -2.5, 32.5, -1.0, 11.0)
    cavity = make_box(-0.3, 40.3, -0.3, 30.3, -2.0, 9.0)
    west_hole = make_box(-4.0, 0.2, 9.6, 20.4, 1.3, 6.4)
    east_hole = make_box(39.8, 44.0, 9.6, 20.4, 1.3, 6.4)
    trapped_cover = outer.cut(cavity).cut(west_hole).cut(east_hole)

    # Confirm static pose has 0.000 mm³ collision (so failure is 100% kinematic DFA, not static overlap!)
    static_ver = verify_assembly(
        synth_contract, {"trapped_top_cover": trapped_cover}, ir=None, companion_step_path=""
    )
    assert static_ver["interference_volume_mm3"] == 0.0
    assert static_ver["dfa_insertion"]["passed"] is False
    assert static_ver["dfa_insertion"]["shells"][0]["insertable"] is False
    assert static_ver["dfa_insertion"]["shells"][0]["insertion_mode"] == "blocked"
    assert static_ver["passed"] is False

    # Direct verify_dfa_insertion API also reports blocked
    dfa_direct = verify_dfa_insertion(pcb, {"trapped_top_cover": trapped_cover}, synth_contract)
    assert dfa_direct["passed"] is False
    assert dfa_direct["shells"][0]["insertable"] is False


def test_screw_terminal_tool_access_and_mating_axis_gates(tmp_path):
    from pathlib import Path
    from ai_mcad.contract import extract_mechanical_contract

    stm32_design = Path(r"E:\Project\AI-EDA\build\stm32-industrial-can-rs485-usbc-4L\design.json")
    if not stm32_design.exists():
        return
    contract = extract_mechanical_contract(stm32_design)
    ir = propose_enclosure_ir(contract, "fdm_3d_print")
    res = build_print3d_enclosure(contract, ir)

    # 1. Positive: J_BUS top screwdriver corridor passes with 0.0 mm³ blockage & mating_axis_matched=True
    ver_ok = verify_assembly(contract, res["solids"], ir=ir, companion_step_path="")
    assert ver_ok["passed"] is True
    bus_ok = next(r for r in ver_ok["port_clearances"]["ports"] if r["port_id"] == "J_BUS")
    assert bus_ok["tool_access_direction"] == "top"
    assert bus_ok["tool_access_corridor_blocked_mm3"] == 0.0
    assert bus_ok["tool_access_passed"] is True
    assert bus_ok["mating_axis_matched"] is True

    # 2. Negative: Seal the top roof above J_BUS screws (0 PCB collision, 0 West corridor blockage)
    # -> permanent tool_access_corridor gate MUST reject!
    j_bus = next(p for p in contract["ports"] if p["id"] == "J_BUS")
    tbb = j_bus["tool_access_bbox_mm"]
    top_bb = res["metrics"]["top_bbox_mm"]
    lid_plug = make_box(
        tbb["xmin"] - 0.5,
        tbb["xmax"] + 0.5,
        tbb["ymin"] - 0.5,
        tbb["ymax"] + 0.5,
        top_bb["zmax"] - 2.4,
        top_bb["zmax"],
    )
    bad_solids = {
        **res["solids"],
        "top_shell": res["solids"]["top_shell"].fuse(lid_plug),
    }
    ver_blocked = verify_assembly(contract, bad_solids, ir=ir, companion_step_path="")
    assert ver_blocked["interference_volume_mm3"] == 0.0
    bus_bad = next(r for r in ver_blocked["port_clearances"]["ports"] if r["port_id"] == "J_BUS")
    assert bus_bad["corridor_blocked_mm3"] == 0.0
    assert bus_bad["tool_access_corridor_blocked_mm3"] > 10.0
    assert bus_bad["tool_access_passed"] is False
    assert bus_bad["passed"] is False
    assert ver_blocked["port_clearances"]["passed"] is False
    assert ver_blocked["passed"] is False

    # 3. Negative: Force vertical top connector J_SWD onto side wall in IR -> mating_axis_matched gate rejects!
    bad_ir = copy.deepcopy(ir)
    swd_pir = next(p for p in bad_ir["ports"] if p["port_id"] == "J_SWD")
    swd_pir["direction"] = "south"
    ver_axis = verify_assembly(contract, res["solids"], ir=bad_ir, companion_step_path="")
    swd_row = next(r for r in ver_axis["port_clearances"]["ports"] if r["port_id"] == "J_SWD")
    assert swd_row["mating_orientation"] == "vertical"
    assert swd_row["mating_axis_matched"] is False
    assert swd_row["passed"] is False
    assert ver_axis["passed"] is False

