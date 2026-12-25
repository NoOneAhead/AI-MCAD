"""Positive & negative unit tests for the universal PCB Mechanical Contract Extractor."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ai_mcad.contract import (
    compute_contract_sha256,
    extract_mechanical_contract,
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
