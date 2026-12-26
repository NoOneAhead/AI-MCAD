"""Positive & negative unit tests for the universal PCB Mechanical Contract Extractor."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ai_mcad.contract import (
    compute_contract_sha256,
    extract_mechanical_contract,
    extract_port_opening_profile,
    load_contract,
    transform_actuation_axis,
    verify_contract_sha256,
)
from ai_mcad.ir import propose_enclosure_ir
from tests.conftest import MONITOR_DESIGN, PILOT_DESIGN, RPI5_DESIGN


def test_rpi5_contract_extraction_positive(rpi5_contract, tmp_path):
    assert verify_contract_sha256(rpi5_contract)
    b = rpi5_contract["board"]
    assert (b["width_mm"], b["height_mm"], b["thickness_mm"]) == (85.0, 56.0, 1.6)
    assert b["component_count"] >= 75
    assert b["component_count"] == len(rpi5_contract["components"])
    assert len(rpi5_contract["mounting_holes"]) == 4
    for mh in rpi5_contract["mounting_holes"]:
        assert mh["diameter_mm"] == 2.75

    pbd = rpi5_contract["ports_by_direction"]
    assert set(pbd["east"]) == {"J_ETH", "J_USB2", "J_USB3"}
    assert set(pbd["south"]) == {"J_USBC", "J_HDMI0", "J_HDMI1"}
    assert {"SW_PWR", "J_PCIE", "J_SD"}.issubset(set(pbd["west"]))
    assert {"D_PWR", "D_ACT", "J_GPIO40", "J_CSI0", "J_DSI1", "J_FAN", "J_UART"}.issubset(set(pbd["top"]))

    sw_pwr = next(p for p in rpi5_contract["ports"] if p["id"] == "SW_PWR")
    assert sw_pwr["package_kind"] == "TACT_BTN_RA_SMD"
    assert sw_pwr["actuation_axis_local"] == "-x"
    assert sw_pwr["actuation_direction"] == "west"
    assert sw_pwr["direction"] == "west"

    primary_thermals = {t["id"] for t in rpi5_contract["thermal_sources"] if t["priority"] == "primary"}
    assert primary_thermals == {"U_SOC", "U_DRAM"}
    by_tid = {t["id"]: t for t in rpi5_contract["thermal_sources"]}
    assert rpi5_contract["thermal_budget"] is not None
    assert rpi5_contract["thermal_budget"]["schema"] == "ThermalPowerBudget/1"
    assert by_tid["U_SOC"]["source"] == "thermal_power_budget"
    assert by_tid["U_SOC"]["tdp_nominal_w"] == 6.5
    assert by_tid["U_SOC"]["recommended_pad_k_w_mk"] == 6.0
    assert by_tid["U_SOC"]["recommended_thermal_pad_gap_mm"] == 0.5
    rf_ids = {r["id"] for r in rpi5_contract["rf_keepouts"]}
    assert rf_ids == {"U_WIFI"}
    assert rpi5_contract["source"]["companion_glb_path"].endswith("raspberry-pi-5-8L.glb")

    # Deterministic SHA256 reproducibility
    out = tmp_path / "mechanical_contract.json"
    c2 = extract_mechanical_contract(RPI5_DESIGN, out)
    assert c2["contract_sha256"] == rpi5_contract["contract_sha256"]
    loaded = load_contract(out)
    assert loaded["contract_sha256"] == rpi5_contract["contract_sha256"]


def test_thermal_budget_sha256_mismatch_rejected_negative(tmp_path):
    bad_budget = tmp_path / "thermal_power_budget.json"
    bad_budget.write_text(
        json.dumps(
            {
                "schema": "ThermalPowerBudget/1",
                "source_design_sha256": "0" * 64,
                "primary_thermal_sources": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        extract_mechanical_contract(RPI5_DESIGN, thermal_budget_path=bad_budget)


def test_universal_extraction_on_other_boards(synthetic_design_path):
    # Synthetic board test
    cs = extract_mechanical_contract(synthetic_design_path)
    assert verify_contract_sha256(cs)
    assert cs["board"]["width_mm"] == 60.0
    assert cs["board"]["height_mm"] == 40.0
    assert len(cs["mounting_holes"]) == 4
    assert "J_USBC" in cs["ports_by_direction"]["east"]
    assert {t["id"] for t in cs["thermal_sources"] if t["priority"] == "primary"} == {"U_MCU"}
    assert {r["id"] for r in cs["rf_keepouts"]} == {"U_BLE"}

    # Real 2-layer AI-EDA boards if available on host
    if MONITOR_DESIGN.exists():
        cm = extract_mechanical_contract(MONITOR_DESIGN)
        assert verify_contract_sha256(cm)
        assert cm["board"]["component_count"] == 10
        assert "J1" in cm["ports_by_direction"]["top"]
    if PILOT_DESIGN.exists():
        cp = extract_mechanical_contract(PILOT_DESIGN)
        assert verify_contract_sha256(cp)
        assert cp["board"]["component_count"] == 21
        assert "cpu_U1" in {t["id"] for t in cp["thermal_sources"]}


def test_contract_tamper_detection_negative(rpi5_contract, tmp_path):
    tampered = copy.deepcopy(rpi5_contract)
    tampered["board"]["thickness_mm"] = 2.0
    assert not verify_contract_sha256(tampered)
    assert compute_contract_sha256(tampered) != rpi5_contract["contract_sha256"]

    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        load_contract(bad_path)


def test_actuation_axis_coordinate_transform_all_orientations():
    # Top-side (bottom=False): CCW rotation around +Z
    expected_top = {
        ("-x", 0): "west",
        ("-x", 90): "south",
        ("-x", 180): "east",
        ("-x", 270): "north",
        ("+x", 0): "east",
        ("+x", 90): "north",
        ("+x", 180): "west",
        ("+x", 270): "south",
        ("-y", 0): "south",
        ("-y", 90): "east",
        ("-y", 180): "north",
        ("-y", 270): "west",
        ("+y", 0): "north",
        ("+y", 90): "west",
        ("+y", 180): "south",
        ("+y", 270): "east",
        ("+z", 0): "top",
        ("+z", 90): "top",
        ("+z", 180): "top",
        ("+z", 270): "top",
        ("-z", 0): "bottom",
        ("-z", 90): "bottom",
        ("-z", 180): "bottom",
        ("-z", 270): "bottom",
    }
    for (axis, rot), exp in expected_top.items():
        assert transform_actuation_axis(axis, rot_deg=rot, bottom=False) == exp

    # Bottom-side (bottom=True): flip local u and z (side=-1), then CCW rotation around +Z
    expected_bottom = {
        ("-x", 0): "east",
        ("-x", 90): "north",
        ("-x", 180): "west",
        ("-x", 270): "south",
        ("+x", 0): "west",
        ("+x", 90): "south",
        ("+x", 180): "east",
        ("+x", 270): "north",
        ("-y", 0): "south",
        ("-y", 90): "east",
        ("-y", 180): "north",
        ("-y", 270): "west",
        ("+y", 0): "north",
        ("+y", 90): "west",
        ("+y", 180): "south",
        ("+y", 270): "east",
        ("+z", 0): "bottom",
        ("+z", 90): "bottom",
        ("+z", 180): "bottom",
        ("+z", 270): "bottom",
        ("-z", 0): "top",
        ("-z", 90): "top",
        ("-z", 180): "top",
        ("-z", 270): "top",
    }
    for (axis, rot), exp in expected_bottom.items():
        assert transform_actuation_axis(axis, rot_deg=rot, bottom=True) == exp

    with pytest.raises(ValueError, match="Invalid actuation_axis"):
        transform_actuation_axis("diagonal", rot_deg=0, bottom=False)


def test_button_actuation_legacy_fallback_and_ir_guard(tmp_path):
    design = {
        "base_key": "btn_axis_test",
        "key": "btn_axis_key",
        "laminate": {"nominal_board_um": 1600, "copper_um": [35, 35], "dielectric_um": [1530]},
        "board": {
            "size": [60000, 40000],
            "copper": [35, 35],
            "dielectric": [1530],
            "npth": [[[4000, 4000], 3200], [[56000, 4000], 3200], [[4000, 36000], 3200], [[56000, 36000], 3200]],
            "parts": [
                {
                    "id": "SW_RA_WEST",
                    "mpn": "PWR-BTN-TACT-SW",
                    "at": [2750, 18000],
                    "rot": 0,
                    "bottom": False,
                    "package": {
                        "body": [4400, 3400],
                        "height": 2600,
                        "kind": "TACT_BTN_RA_SMD",
                        "source": {"actuation_axis": "-x"},
                    },
                },
                {
                    "id": "SW_RA_SOUTH",
                    "mpn": "PWR-BTN-TACT-SW",
                    "at": [20000, 2750],
                    "rot": 90,
                    "bottom": False,
                    "package": {
                        "body": [4400, 3400],
                        "height": 2600,
                        "kind": "TACT_BTN_RA_SMD",
                        "source": {"actuation_axis": "-x"},
                    },
                },
                {
                    "id": "SW_LEGACY_VERT",
                    "mpn": "B3U-1000P",
                    "at": [2500, 28000],
                    "rot": 0,
                    "bottom": False,
                    "package": {
                        "body": [3000, 2500],
                        "height": 1600,
                        "kind": "TACT_BTN_SMD",
                        "source": {},
                    },
                },
                {
                    "id": "SW_BOT_VERT",
                    "mpn": "B3U-1000P",
                    "at": [2500, 10000],
                    "rot": 0,
                    "bottom": True,
                    "package": {
                        "body": [3000, 2500],
                        "height": 1600,
                        "kind": "TACT_BTN_SMD",
                        "source": {"actuation_axis": "+z"},
                    },
                },
                {
                    "id": "SW_LEGACY_RA_EAST",
                    "mpn": "TS-1187A-RA",
                    "at": [57500, 20000],
                    "rot": 0,
                    "bottom": False,
                    "package": {
                        "body": [4000, 3200],
                        "height": 2500,
                        "kind": "TACT_BTN_RA_SMD",
                        "source": {},
                    },
                },
            ],
        },
    }
    dp = tmp_path / "design.json"
    dp.write_text(json.dumps(design), encoding="utf-8")
    contract = extract_mechanical_contract(dp)
    by_id = {p["id"]: p for p in contract["ports"]}

    assert by_id["SW_RA_WEST"]["actuation_axis_local"] == "-x"
    assert by_id["SW_RA_WEST"]["actuation_direction"] == "west"
    assert by_id["SW_RA_WEST"]["direction"] == "west"

    assert by_id["SW_RA_SOUTH"]["actuation_axis_local"] == "-x"
    assert by_id["SW_RA_SOUTH"]["actuation_direction"] == "south"
    assert by_id["SW_RA_SOUTH"]["direction"] == "south"

    # Legacy vertical tactile switch near West edge (xmin=1.0 <= 5.0) MUST default to "top", never "west"!
    assert by_id["SW_LEGACY_VERT"]["actuation_axis_local"] is None
    assert by_id["SW_LEGACY_VERT"]["actuation_direction"] == "top"
    assert by_id["SW_LEGACY_VERT"]["direction"] == "top"

    assert by_id["SW_BOT_VERT"]["actuation_axis_local"] == "+z"
    assert by_id["SW_BOT_VERT"]["actuation_direction"] == "bottom"
    assert by_id["SW_BOT_VERT"]["direction"] == "bottom"

    assert by_id["SW_LEGACY_RA_EAST"]["actuation_axis_local"] is None
    assert by_id["SW_LEGACY_RA_EAST"]["actuation_direction"] == "east"
    assert by_id["SW_LEGACY_RA_EAST"]["direction"] == "east"

    # IR strategy guard: only side-actuated buttons receive cantilever_button on 3D print
    ir = propose_enclosure_ir(contract, "fdm_3d_print")
    ir_by_id = {p["port_id"]: p for p in ir["ports"]}
    assert ir_by_id["SW_RA_WEST"]["style"] == "cantilever_button"
    assert ir_by_id["SW_RA_SOUTH"]["style"] == "cantilever_button"
    assert ir_by_id["SW_LEGACY_RA_EAST"]["style"] == "cantilever_button"
    assert ir_by_id["SW_LEGACY_VERT"]["style"] == "cutout"
    assert ir_by_id["SW_LEGACY_VERT"]["direction"] == "top"
    assert ir_by_id["SW_BOT_VERT"]["style"] == "cutout"
    assert ir_by_id["SW_BOT_VERT"]["direction"] == "bottom"


def test_opening_profile_extraction_generic(rpi5_contract):
    by_id = {p["id"]: p for p in rpi5_contract["ports"]}
    usbc_prof = by_id["J_USBC"]["opening_profile"]
    assert usbc_prof["shape"] == "stadium"
    assert usbc_prof["width_mm"] == 8.94
    assert usbc_prof["height_mm"] == 3.1
    assert usbc_prof["z_min_mm"] == 1.76
    assert usbc_prof["z_max_mm"] == 4.86
    assert usbc_prof["corner_radius_mm"] == 1.302

    for hid in ("J_HDMI0", "J_HDMI1"):
        hprof = by_id[hid]["opening_profile"]
        assert hprof["shape"] == "trapezoid"
        assert hprof["width_mm"] == 6.45
        assert hprof["height_mm"] == 3.05
        assert hprof["z_min_mm"] == 1.74
        assert hprof["z_max_mm"] == 4.79
        assert hprof["chamfer_mm"] == 0.85

    eth_prof = by_id["J_ETH"]["opening_profile"]
    assert eth_prof["shape"] == "rect"
    assert eth_prof["z_min_mm"] == 1.65

    # Standard full-size HDMI Type-A (generic, board-agnostic)
    std_hdmi_part = {
        "id": "J_HDMI_FULL",
        "mpn": "HDMI-A-19P-SMD",
        "bottom": False,
        "package": {"kind": "HDMI_A_SMD"},
    }
    std_bb = {"xmin": 20.0, "xmax": 35.0, "ymin": -1.0, "ymax": 11.0, "zmin": 1.6, "zmax": 7.6}
    std_prof = extract_port_opening_profile(std_hdmi_part, "shielded_io", "south", std_bb, 1.6)
    assert std_prof is not None
    assert std_prof["shape"] == "trapezoid"
    assert std_prof["width_mm"] == 14.8
    assert std_prof["height_mm"] == 5.8
    assert std_prof["chamfer_mm"] == 1.8
    assert std_prof["z_min_mm"] == 1.74

    # Generic non-USB-C/HDMI side receptacle falls back to rect
    rj_part = {"id": "J_AUX", "mpn": "CONN-AUX", "bottom": False, "package": {"kind": "CONN_SHIELDED"}}
    rj_bb = {"xmin": 80.0, "xmax": 86.0, "ymin": 10.0, "ymax": 20.0, "zmin": 1.6, "zmax": 8.0}
    rj_prof = extract_port_opening_profile(rj_part, "shielded_io", "east", rj_bb, 1.6)
    assert rj_prof is not None
    assert rj_prof["shape"] == "rect"
    assert rj_prof["z_min_mm"] == 1.65


def test_vertical_vs_right_angle_connectors_and_screw_terminal_tool_access(tmp_path):
    design = {
        "base_key": "mating_orient_test",
        "key": "mating_orient_key",
        "laminate": {"nominal_board_um": 1600, "copper_um": [35, 35], "dielectric_um": [1530]},
        "board": {
            "size": [80000, 56000],
            "copper": [35, 35],
            "dielectric": [1530],
            "npth": [[[4500, 4500], 3200], [[75500, 4500], 3200], [[4500, 51500], 3200], [[75500, 51500], 3200]],
            "parts": [
                {
                    # Vertical JST-XH placed right at the East edge (xmax=79.5 <= 0.5 mm from edge!)
                    # MUST stay mating_orientation="vertical", direction="top" (never misclassified as "east")!
                    "id": "J_VERT_XH",
                    "mpn": "B4B-XH-A",
                    "at": [76600, 14000],
                    "rot": 90,
                    "bottom": False,
                    "package": {
                        "body": [12400, 5800],
                        "height": 7000,
                        "kind": "JST_XH_4P",
                        "source": {"connector": True},
                    },
                },
                {
                    # Right-angle JST-XH at East edge -> MUST resolve to "right_angle", "east", with rect opening_profile
                    "id": "J_RA_XH",
                    "mpn": "S4B-XH-A",
                    "at": [76350, 32000],
                    "rot": 90,
                    "bottom": False,
                    "package": {
                        "body": [12400, 11500],
                        "height": 6100,
                        "kind": "JST_XH_4P_RA",
                        "source": {"connector": True},
                    },
                },
                {
                    # Phoenix 4P screw terminal at West edge -> West wire entry + Top screwdriver tool access
                    "id": "J_TERM",
                    "mpn": "1984633",
                    "at": [2200, 40350],
                    "rot": 270,
                    "bottom": False,
                    "package": {
                        "body": [14600, 8200],
                        "height": 8500,
                        "kind": "PHOENIX_PT_4P",
                        "source": {},
                    },
                },
            ],
        },
    }
    dp = tmp_path / "design.json"
    dp.write_text(json.dumps(design), encoding="utf-8")
    contract = extract_mechanical_contract(dp)
    by_id = {p["id"]: p for p in contract["ports"]}

    assert by_id["J_VERT_XH"]["mating_orientation"] == "vertical"
    assert by_id["J_VERT_XH"]["direction"] == "top"

    assert by_id["J_RA_XH"]["mating_orientation"] == "right_angle"
    assert by_id["J_RA_XH"]["direction"] == "east"
    assert by_id["J_RA_XH"]["opening_profile"]["shape"] == "rect"
    assert by_id["J_RA_XH"]["opening_profile"]["width_mm"] == 12.4

    assert by_id["J_TERM"]["mating_orientation"] == "right_angle"
    assert by_id["J_TERM"]["direction"] == "west"
    assert by_id["J_TERM"]["tool_access_direction"] == "top"
    tbb = by_id["J_TERM"]["tool_access_bbox_mm"]
    assert 0.0 <= tbb["xmin"] < 2.2 < tbb["xmax"] <= 5.0
    assert tbb["ymin"] == 33.85 and tbb["ymax"] == 46.85
    assert tbb["zmax"] == 10.1

    ir = propose_enclosure_ir(contract, "fdm_3d_print")
    ir_by_id = {p["port_id"]: p for p in ir["ports"]}
    assert ir_by_id["J_TERM"]["tool_access_direction"] == "top"
    assert ir_by_id["J_TERM"]["tool_access_style"] == "screwdriver_window"
    assert ir_by_id["J_VERT_XH"]["mating_orientation"] == "vertical"
    assert ir_by_id["J_RA_XH"]["mating_orientation"] == "right_angle"
