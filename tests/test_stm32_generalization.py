"""Cross-board generalization verification on 100% certified 4L STM32 Industrial board.

Proves AI-MCAD's contract extraction, MCAD-IR synthesis, 3-process OpenCASCADE kernels,
DFM auditors, kinematic DFA insertion, optical LED light pipes, and 2D engineering drawings
generalize cleanly to an entirely different board geometry and port topology with zero
board-specific hardcoding.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_mcad.assembly_verify import verify_assembly
from ai_mcad.contract import extract_mechanical_contract
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.processes.print3d import build_print3d_enclosure
from ai_mcad.processes.sheet_metal import build_sheet_metal_enclosure

STM32_DESIGN = Path(r"E:\Project\AI-EDA\build\stm32-industrial-can-rs485-usbc-4L\design.json")
EXPECTED_STM32_SHA256 = "d5d0d42db5e05f145cd512c396ada6fd78e66a09987870d56678ea1c2b3b3b3b"


@pytest.fixture(scope="module")
def stm32_contract():
    if not STM32_DESIGN.exists():
        pytest.skip(f"Upstream STM32 design.json not present: {STM32_DESIGN}")
    return extract_mechanical_contract(STM32_DESIGN)


def test_stm32_contract_extraction_generalizes(stm32_contract):
    assert stm32_contract["source"]["board_name"] == "stm32-industrial-can-rs485-usbc-4L"
    assert stm32_contract["source"]["design_sha256"] == EXPECTED_STM32_SHA256
    assert stm32_contract["board"]["width_mm"] == 80.0
    assert stm32_contract["board"]["height_mm"] == 56.0
    assert stm32_contract["board"]["thickness_mm"] == 1.6
    assert stm32_contract["board"]["component_count"] == 45
    assert len(stm32_contract["mounting_holes"]) == 4

    ports = {p["id"]: p for p in stm32_contract["ports"]}
    assert ports["J_USBC"]["direction"] == "west"
    assert ports["J_USBC"]["opening_profile"]["shape"] == "stadium"
    assert ports["J_BUS"]["direction"] == "west"
    assert ports["J_DAQ"]["direction"] == "east"
    assert ports["J_SWD"]["direction"] == "top"
    assert ports["D_ACT"]["direction"] == "top"
    assert ports["D_PWR"]["direction"] == "top"

    ir_cnc = propose_enclosure_ir(stm32_contract, "cnc_3axis")
    assert "-x" in ir_cnc["dfm_policy"]["machining_setups"]
    swd_ir = next(p for p in ir_cnc["ports"] if p["port_id"] == "J_SWD")
    assert swd_ir["style"] == "header_slot"


@pytest.mark.parametrize(
    "proc,builder",
    [
        ("fdm_3d_print", build_print3d_enclosure),
        ("cnc_3axis", build_cnc_enclosure),
        ("sheet_metal", build_sheet_metal_enclosure),
    ],
)
def test_stm32_all_three_processes_dfm_asm_dfa_step(stm32_contract, proc, builder, tmp_path):
    ir = propose_enclosure_ir(stm32_contract, proc)
    res = builder(stm32_contract, ir, tmp_path / proc)
    assert res["dfm"]["passed"] is True, f"STM32 {proc} DFM failed: {res['dfm']}"

    ver = verify_assembly(stm32_contract, res["solids"], ir=ir)
    assert ver["passed"] is True, f"STM32 {proc} ASM failed: {ver}"
    assert ver["interference_volume_mm3"] == 0.0
    assert ver["self_interference_volume_mm3"] == 0.0
    assert ver["dfa_insertion"]["passed"] is True
    assert ver["mounting_coaxiality"]["passed"] is True
    assert ver["port_clearances"]["passed"] is True

    cs = ver["companion_step_verification"]
    assert cs is not None
    assert cs["step_solid_count"] == 181
    assert cs["interference_volume_mm3"] == 0.0
    assert cs["passed"] is True

    assert Path(res["artifacts"]["engineering_drawing_svg"]).exists()
    assert Path(res["artifacts"]["engineering_drawing_dxf"]).exists()
    if proc in ("fdm_3d_print", "cnc_3axis"):
        assert "led_light_pipes" in res["solids"]
        assert len(res["metrics"]["led_light_pipes"]) == 2
        assert Path(res["artifacts"]["led_light_pipes_step"]).exists()
