"""Positive & negative unit tests for the AI-MCAD stdio MCP server."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ai_mcad import mcp_server
from tests.conftest import RPI5_DESIGN


def test_mcp_server_registers_expected_tools():
    tools = asyncio.run(mcp_server.app.list_tools())
    names = {t.name for t in tools}
    expected = {
        "extract_pcb_contract",
        "inspect_contract",
        "propose_enclosure_ir",
        "build_enclosure",
        "audit_dfm",
        "verify_assembly",
        "build_viewer",
    }
    assert expected.issubset(names)


def test_mcp_end_to_end_tool_flow_positive(tmp_path):
    contract_file = tmp_path / "mechanical_contract.json"
    c_out = mcp_server.extract_pcb_contract(str(RPI5_DESIGN), str(contract_file))
    assert len(c_out["contract_sha256"]) == 64
    assert c_out["board"]["component_count"] >= 75

    insp = mcp_server.inspect_contract(str(contract_file))
    assert insp["valid_sha256"] is True

    ir_file = tmp_path / "cnc_ir.json"
    p_out = mcp_server.propose_enclosure_ir(str(contract_file), process="cnc_3axis", output_path=str(ir_file))
    assert p_out["process"] == "cnc_3axis"
    assert ir_file.exists()

    cnc_dir = tmp_path / "cnc_build"
    b_out = mcp_server.build_enclosure(
        contract_path=str(contract_file),
        output_dir=str(cnc_dir),
        ir_path=str(ir_file),
        verify=True,
        include_companion_step=False,
    )
    assert b_out["dfm_passed"] is True
    assert b_out["assembly_verification"]["passed"] is True
    assert b_out["assembly_verification"]["interference_volume_mm3"] == 0.0

    # Independent audit_dfm tool on exported STEP (passing declared IR machining policy)
    a_out = mcp_server.audit_dfm(
        process="cnc_3axis",
        step_path=b_out["artifacts"]["top_step"],
        part_name="cnc_top_armor",
        policy=p_out["ir"]["dfm_policy"],
    )
    assert a_out["passed"] is True

    # Independent verify_assembly tool on exported STEP files
    v_out = mcp_server.verify_assembly(
        contract_path=str(contract_file),
        enclosure_step_paths={
            "cnc_top_armor": b_out["artifacts"]["top_step"],
            "cnc_bottom_base": b_out["artifacts"]["bottom_step"],
        },
        ir_path=str(ir_file),
    )
    assert v_out["passed"] is True
    assert v_out["interference_volume_mm3"] == 0.0


def test_mcp_rejects_invalid_inputs_negative(tmp_path):
    with pytest.raises(ToolError):
        mcp_server.extract_pcb_contract(str(tmp_path / "does_not_exist.json"))
    with pytest.raises(ToolError):
        mcp_server.audit_dfm("cnc_3axis", str(tmp_path / "missing.step"))
