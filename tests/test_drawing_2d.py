"""Unit tests for automatic 3-view 2D manufacturing drawings (SVG + layered R2010 DXF)."""

from __future__ import annotations

import ezdxf

from ai_mcad.drawing_2d import export_engineering_drawing
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.processes.print3d import build_print3d_enclosure
from ai_mcad.processes.sheet_metal import build_sheet_metal_enclosure


def test_engineering_drawing_svg_and_dxf_layers_and_titleblock(rpi5_contract, tmp_path):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res = build_cnc_enclosure(rpi5_contract, ir, tmp_path / "cnc")

    svg_path = tmp_path / "cnc" / "engineering_drawing.svg"
    dxf_path = tmp_path / "cnc" / "engineering_drawing.dxf"
    assert svg_path.exists() and svg_path.stat().st_size > 1000
    assert dxf_path.exists() and dxf_path.stat().st_size > 1000
    assert res["artifacts"]["engineering_drawing_svg"] == str(svg_path)
    assert res["artifacts"]["engineering_drawing_dxf"] == str(dxf_path)

    svg_text = svg_path.read_text(encoding="utf-8")
    assert rpi5_contract["source"]["board_name"].upper() in svg_text
    assert rpi5_contract["source"]["design_sha256"][:16] in svg_text
    assert rpi5_contract["contract_sha256"][:16] in svg_text
    assert "TOP VIEW" in svg_text
    assert "FRONT VIEW" in svg_text
    assert "RIGHT VIEW" in svg_text
    assert "+/-0.05" in svg_text
    assert "Ra 1.6" in svg_text
    assert "+Z / -Z / -Y" in svg_text
    assert "MH1" in svg_text and "MH4" in svg_text

    doc = ezdxf.readfile(str(dxf_path))
    layer_names = {layer.dxf.name for layer in doc.layers}
    assert {"OUTLINE", "FEATURES", "DIMS", "TITLEBLOCK"}.issubset(layer_names)
    msp = doc.modelspace()
    outline_entities = [e for e in msp if e.dxf.layer == "OUTLINE"]
    dim_entities = [e for e in msp if e.dxf.layer == "DIMS"]
    tb_entities = [e for e in msp if e.dxf.layer == "TITLEBLOCK"]
    assert len(outline_entities) >= 40
    assert len(dim_entities) >= 10
    assert len(tb_entities) >= 8


def test_engineering_drawing_all_processes_tolerances(rpi5_contract, tmp_path):
    for proc, builder, expected_tol in (
        ("fdm_3d_print", build_print3d_enclosure, "+/-0.20"),
        ("sheet_metal", build_sheet_metal_enclosure, "+/-0.15"),
    ):
        ir = propose_enclosure_ir(rpi5_contract, proc)
        res = builder(rpi5_contract, ir)
        meta = export_engineering_drawing(res["solids"], rpi5_contract, res["dfm"], proc, tmp_path / proc)
        assert meta["tolerance_mm"] == float(expected_tol.replace("+/-", ""))
        assert meta["visible_curves"] >= 20
        assert meta["mounting_holes"] == len(rpi5_contract["mounting_holes"])
        svg_text = (tmp_path / proc / "engineering_drawing.svg").read_text(encoding="utf-8")
        assert expected_tol in svg_text
        assert rpi5_contract["source"]["design_sha256"][:16] in svg_text
