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
    verify_contract_sha256,
)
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
    assert {"SW_PWR", "D_PWR", "D_ACT", "J_PCIE", "J_SD"}.issubset(set(pbd["west"]))
    assert {"J_GPIO40", "J_CSI0", "J_DSI1", "J_FAN", "J_UART"}.issubset(set(pbd["top"]))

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
