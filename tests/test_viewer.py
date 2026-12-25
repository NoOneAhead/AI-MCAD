"""Unit tests verifying WebGL PBR viewer embeds AI-EDA native high-detail GLB PCB when available."""

from __future__ import annotations

from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.viewer import build_webgl_viewer


def test_viewer_embeds_native_aieda_glb_with_pbr_materials(rpi5_contract, tmp_path):
    ir = propose_enclosure_ir(rpi5_contract, "cnc_3axis")
    res = build_cnc_enclosure(rpi5_contract, ir)
    out_html = tmp_path / "viewer.html"
    build_webgl_viewer(
        rpi5_contract,
        {
            "cnc_3axis": {
                "title": "CNC 6061-T6",
                "material": "AL 6061-T6",
                "solids": res["solids"],
                "metrics": res["metrics"],
                "dfm": res["dfm"],
                "verification": {"passed": True, "interference_volume_mm3": 0.0},
            }
        },
        out_html,
    )
    html = out_html.read_text(encoding="utf-8")
    assert '"source":"ai-eda-native-glb"' in html
    import re
    m_tri = re.search(r'"triangles":(\d+)', html)
    assert m_tri is not None and int(m_tri.group(1)) >= 10000
    assert "AIEDA_GLB_ENIG_Gold" in html
    assert "AIEDA_GLB_Copper_Trace" in html
    assert "AIEDA_GLB_USB_Blue" in html
