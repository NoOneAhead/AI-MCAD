"""Unit tests verifying WebGL PBR viewer embeds AI-EDA native high-detail GLB PCB and contract-driven port labels."""

from __future__ import annotations

import json
import re

from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.viewer import build_port_labels, build_webgl_viewer, format_port_label


def test_format_port_label_and_build_port_labels_generic():
    samples = [
        (
            {
                "id": "J_HDMI0",
                "category": "shielded_io",
                "package_kind": "MICRO_HDMI_SMD",
                "mpn": "MICRO-HDMI-D-SMD",
                "direction": "south",
                "bbox_mm": {"xmin": 20.0, "xmax": 27.4, "ymin": -1.05, "ymax": 6.35, "zmin": 1.6, "zmax": 4.8},
            },
            "Micro-HDMI",
            "display",
        ),
        (
            {
                "id": "J_HDMI_STD",
                "category": "shielded_io",
                "package_kind": "HDMI_A_SMD",
                "mpn": "HDMI-A-19P",
                "direction": "south",
                "bbox_mm": {"xmin": 10.0, "xmax": 24.0, "ymin": -1.0, "ymax": 10.0, "zmin": 1.6, "zmax": 7.5},
            },
            "· HDMI",
            "display",
        ),
        (
            {
                "id": "J_USBC",
                "category": "shielded_io",
                "package_kind": "USBC_16P_SMD",
                "mpn": "USB4110-GF-A",
                "direction": "south",
                "bbox_mm": {"xmin": 7.5, "xmax": 17.3, "ymin": -1.05, "ymax": 7.55, "zmin": 1.6, "zmax": 4.86},
            },
            "USB-C",
            "power",
        ),
        (
            {
                "id": "J_DSI1",
                "category": "ribbon_fpc",
                "package_kind": "MIPI_CSI_FPC_ZIF",
                "mpn": "MIPI-FPC-ZIF-22P",
                "direction": "top",
                "bbox_mm": {"xmin": 45.5, "xmax": 57.1, "ymin": 7.0, "ymax": 11.4, "zmin": 1.6, "zmax": 4.3},
            },
            "MIPI-DSI",
            "display",
        ),
        (
            {
                "id": "J_CSI0",
                "category": "ribbon_fpc",
                "package_kind": "MIPI_CSI_FPC_ZIF",
                "mpn": "MIPI-FPC-ZIF-22P",
                "direction": "top",
                "bbox_mm": {"xmin": 45.6, "xmax": 57.2, "ymin": 1.6, "ymax": 6.0, "zmin": 1.6, "zmax": 4.3},
            },
            "MIPI-CSI",
            "display",
        ),
        (
            {
                "id": "SW_PWR",
                "category": "button",
                "package_kind": "TACT_BTN_RA_SMD",
                "mpn": "PWR-BTN-TACT-SW",
                "direction": "west",
                "actuation_direction": "west",
                "bbox_mm": {"xmin": 0.55, "xmax": 4.95, "ymin": 16.0, "ymax": 19.4, "zmin": 1.6, "zmax": 4.2},
            },
            "BTN (west)",
            "control",
        ),
        (
            {
                "id": "J_CUSTOM_AUX",
                "category": "header",
                "package_kind": "MOLEX_2P",
                "mpn": "53047-0210",
                "direction": "north",
                "bbox_mm": {"xmin": 12.0, "xmax": 16.0, "ymin": 36.0, "ymax": 40.0, "zmin": 1.6, "zmax": 5.0},
            },
            "J_CUSTOM_AUX (header)",
            "generic",
        ),
    ]

    for port, expected_substr, expected_tone in samples:
        lbl, tone = format_port_label(port)
        assert expected_substr in lbl, f"Expected {expected_substr!r} in {lbl!r}"
        assert tone == expected_tone

    synthetic_contract = {"ports": [p for p, _, _ in samples]}
    labels = build_port_labels(synthetic_contract)
    assert len(labels) == len(samples)
    by_id = {x["id"]: x for x in labels}
    # Side ports pin anchor at top/bottom lip and pull label_anchor significantly along +Z/-Z so connectors stay unobstructed
    hdmi0_cz = 0.5 * (1.6 + 4.8)
    assert by_id["J_HDMI0"]["anchor_mm"][0] == 23.7 and by_id["J_HDMI0"]["anchor_mm"][1] == -1.05
    assert by_id["J_HDMI0"]["label_anchor_mm"][1] < by_id["J_HDMI0"]["anchor_mm"][1] - 1.9
    assert abs(by_id["J_HDMI0"]["label_anchor_mm"][2] - hdmi0_cz) >= 4.0

    usbc_cz = 0.5 * (1.6 + 4.86)
    hdmi_std_cz = 0.5 * (1.6 + 7.5)
    assert by_id["J_USBC"]["anchor_mm"][0] == 12.4 and by_id["J_USBC"]["anchor_mm"][1] == -1.05
    assert abs(by_id["J_USBC"]["label_anchor_mm"][2] - usbc_cz) >= 4.0
    # Adjacent South ports sorted by X (J_USBC=12.4, J_HDMI_STD=17.0, J_HDMI0=23.7) alternate UP/DOWN tiers
    # and stagger close same-tier neighbors so they never overlap or block connector fronts
    assert (by_id["J_USBC"]["label_anchor_mm"][2] - usbc_cz) * (by_id["J_HDMI_STD"]["label_anchor_mm"][2] - hdmi_std_cz) < 0.0
    assert (by_id["J_HDMI_STD"]["label_anchor_mm"][2] - hdmi_std_cz) * (by_id["J_HDMI0"]["label_anchor_mm"][2] - hdmi0_cz) < 0.0
    assert abs(by_id["J_USBC"]["label_anchor_mm"][2] - by_id["J_HDMI0"]["label_anchor_mm"][2]) >= 2.0

    sw_cz = 0.5 * (1.6 + 4.2)
    assert by_id["SW_PWR"]["anchor_mm"][0] == 0.55 and by_id["SW_PWR"]["anchor_mm"][1] == 17.7
    assert by_id["SW_PWR"]["label_anchor_mm"][0] < by_id["SW_PWR"]["anchor_mm"][0] - 1.9
    assert abs(by_id["SW_PWR"]["label_anchor_mm"][2] - sw_cz) >= 4.0

    # Top DSI anchor sits on zmax face and offsets outward along +Z
    assert by_id["J_DSI1"]["anchor_mm"] == [51.3, 9.2, 4.3]
    assert by_id["J_DSI1"]["label_anchor_mm"][2] > by_id["J_DSI1"]["anchor_mm"][2] + 4.0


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
    m_tri = re.search(r'"triangles":(\d+)', html)
    assert m_tri is not None and int(m_tri.group(1)) >= 13000
    assert "AIEDA_GLB_ENIG_Gold" in html
    assert "AIEDA_GLB_Copper_Trace" in html
    assert "AIEDA_GLB_USB_Blue" in html

    # Verify contract-driven 3D port labels, UI toggle, automation hooks, and 100% offline bundle
    assert "Port Labels" in html
    assert 'id="chkShowLabels" checked' in html
    assert "setShowLabels" in html
    assert "getPortLabels" in html

    m_scene = re.search(r"const SCENE = (\{.*?\});\n", html)
    assert m_scene is not None
    scene = json.loads(m_scene.group(1))
    label_map = {x["id"]: x for x in scene["port_labels"]}
    expected_ids = {
        "J_HDMI0", "J_HDMI1", "J_USBC", "J_DSI1", "J_CSI0",
        "J_ETH", "J_USB3", "J_USB2", "J_SD", "SW_PWR",
        "J_PCIE", "J_GPIO40", "D_PWR", "D_ACT", "J_FAN", "J_UART",
    }
    assert expected_ids.issubset(label_map.keys())
    assert "Micro-HDMI" in label_map["J_HDMI0"]["label"]
    assert "Micro-HDMI" in label_map["J_HDMI1"]["label"]
    assert "USB-C" in label_map["J_USBC"]["label"]
    assert "MIPI-DSI" in label_map["J_DSI1"]["label"]
    assert "MIPI-CSI" in label_map["J_CSI0"]["label"]
    assert "BTN" in label_map["SW_PWR"]["label"] and "west" in label_map["SW_PWR"]["label"]

    # South ports (USB-C / Micro-HDMI0 / Micro-HDMI1) must pull labels vertically clear of openings
    ports_by_id = {p["id"]: p for p in rpi5_contract["ports"]}
    for sid in ("J_USBC", "J_HDMI0", "J_HDMI1"):
        bb = ports_by_id[sid]["bbox_mm"]
        cz = 0.5 * (bb["zmin"] + bb["zmax"])
        assert abs(label_map[sid]["label_anchor_mm"][2] - cz) >= 4.0

    # Verify hardware PBR toggle, distinct PBR materials, and layered explode Z ordering
    assert 'id="chkShowHardware" checked' in html
    assert "显示紧固件与辅料" in html
    assert "setShowHardware" in html
    cnc_meshes = {m["id"]: m for m in scene["processes"]["cnc_3axis"]["meshes"]}
    assert {"cnc_top_armor", "cnc_bottom_base", "fasteners_top", "thermal_pads", "rubber_feet", "led_light_pipes"}.issubset(
        cnc_meshes.keys()
    )
    assert cnc_meshes["fasteners_top"]["is_hardware"] is True
    assert cnc_meshes["thermal_pads"]["is_hardware"] is True
    assert cnc_meshes["thermal_pads"]["is_optical"] is True
    assert cnc_meshes["rubber_feet"]["is_hardware"] is True
    assert cnc_meshes["cnc_top_armor"]["is_hardware"] is False
    # Layered exploded animation: top screws > top armor > light pipes > thermal pads > 0 > bottom base > rubber feet
    assert (
        cnc_meshes["fasteners_top"]["explode_z"]
        > cnc_meshes["cnc_top_armor"]["explode_z"]
        > cnc_meshes["led_light_pipes"]["explode_z"]
        > cnc_meshes["thermal_pads"]["explode_z"]
        > 0.0
        > cnc_meshes["cnc_bottom_base"]["explode_z"]
        > cnc_meshes["rubber_feet"]["explode_z"]
    )

    # Zero external CDN or remote asset fetches (SVG XML namespace URI is a local DOM identifier, not a fetch)
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r'url\(\s*["\']?https?://', html, flags=re.IGNORECASE)
    assert "cdnjs" not in html.lower() and "unpkg.com" not in html.lower() and "jsdelivr" not in html.lower()
