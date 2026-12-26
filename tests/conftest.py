"""Shared pytest fixtures for AI-MCAD positive and negative verification tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_mcad.contract import extract_mechanical_contract

AIEDA_ROOT = Path(os.environ["AIEDA_ROOT"]) if os.environ.get("AIEDA_ROOT") else (ROOT.parent / "AI-EDA")
RPI5_DESIGN = AIEDA_ROOT / "build" / "raspberry-pi-5-8L" / "design.json"
STM32_DESIGN = AIEDA_ROOT / "build" / "stm32-industrial-can-rs485-usbc-4L" / "design.json"
MONITOR_DESIGN = AIEDA_ROOT / "build" / "atlas-link" / "monitor_prototype" / "package" / "design.json"
PILOT_DESIGN = AIEDA_ROOT / "build" / "atlas-link" / "pilot-term" / "package" / "design.json"


@pytest.fixture(scope="session")
def rpi5_contract() -> dict:
    if not RPI5_DESIGN.exists():
        pytest.skip(f"Upstream AI-EDA benchmark board not present: {RPI5_DESIGN} (set AIEDA_ROOT)")
    return extract_mechanical_contract(RPI5_DESIGN)


@pytest.fixture(scope="session")
def stm32_design_path() -> Path:
    if not STM32_DESIGN.exists():
        pytest.skip(f"Upstream STM32 design.json not present: {STM32_DESIGN} (set AIEDA_ROOT)")
    return STM32_DESIGN


@pytest.fixture(scope="session")
def stm32_contract(stm32_design_path: Path) -> dict:
    return extract_mechanical_contract(stm32_design_path)


@pytest.fixture(scope="session")
def synthetic_design_path(tmp_path_factory) -> Path:
    """Create a synthetic minimal AI-EDA design.json for generic board-agnostic tests."""
    d = {
        "base_key": "synthetic_test_rev1",
        "key": "synthetic_key",
        "laminate": {"nominal_board_um": 1600, "copper_um": [35, 35], "dielectric_um": [1530]},
        "board": {
            "size": [60000, 40000],
            "copper": [35, 35],
            "dielectric": [1530],
            "npth": [[[4000, 4000], 3200], [[56000, 4000], 3200], [[4000, 36000], 3200], [[56000, 36000], 3200]],
            "parts": [
                {
                    "id": "U_MCU",
                    "mpn": "STM32H743VIT6",
                    "at": [30000, 20000],
                    "rot": 0,
                    "bottom": False,
                    "package": {"body": [14000, 14000], "height": 1600, "kind": "LQFP100"},
                },
                {
                    "id": "J_USBC",
                    "mpn": "USB4105",
                    "at": [56000, 20000],
                    "rot": 90,
                    "bottom": False,
                    "package": {
                        "body": [9000, 7500],
                        "height": 3200,
                        "kind": "USBC_SMD",
                        "source": {"connector": True},
                    },
                },
                {
                    "id": "U_BLE",
                    "mpn": "NRF52840-RF",
                    "at": [15000, 28000],
                    "rot": 0,
                    "bottom": False,
                    "package": {"body": [8000, 8000], "height": 1800, "kind": "RF_SHIELD"},
                },
            ],
        },
    }
    p = tmp_path_factory.mktemp("synth") / "design.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p
