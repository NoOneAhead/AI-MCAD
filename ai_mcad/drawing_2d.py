"""Automatic 2D Manufacturing Engineering Drawing Exporter (3-View Orthographic SVG + R2010 DXF).

Produces vendor-ready quotation & QC inspection drawings directly from OpenCASCADE B-Rep solids:
- Standard 3-view orthographic projection (Top +Z, Front/South -Y, Right/East +X) via HLRBRep_Algo
- Overall L x W x H dimensional callouts with process-appropriate ISO general tolerances
  (CNC +/-0.05 mm, Sheet Metal +/-0.15 mm, 3D Print +/-0.20 mm)
- Mounting hole coordinate & diameter table (MH1..MHn)
- Process DFM metadata (min wall thickness, surface finish Ra, CNC declared machining setups)
- Standard bottom-right ISO/ASME title block stamped with board_name, process,
  design_sha256[:16], contract_sha256[:16], and UTC date
- Dual output: high-contrast browser-viewable SVG + layered R2010 DXF
  (OUTLINE / FEATURES / DIMS / TITLEBLOCK)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cadquery as cq
import ezdxf

from .geometry import _extract_hlr_segments, _normalize_polylines, solid_bbox_mm
from .hardware import is_hardware_part_name

_PROCESS_DRAWING_META: dict[str, dict[str, Any]] = {
    "cnc_3axis": {
        "label": "CNC MILLING (AL 6061-T6)",
        "tolerance_mm": 0.05,
        "roughness": "Ra 1.6 um",
        "finish": "Bead Blast + Type II Black Anodize",
    },
    "sheet_metal": {
        "label": "SHEET METAL (AL 5052-H32, t=1.0 mm)",
        "tolerance_mm": 0.15,
        "roughness": "Ra 3.2 um",
        "finish": "Deburr + Matte Powder Coat / Clear Anodize",
    },
    "fdm_3d_print": {
        "label": "FDM 3D PRINT (PETG-CF, 0.2 mm Layer)",
        "tolerance_mm": 0.20,
        "roughness": "Ra 6.3 um",
        "finish": "As-Printed (Support-Free 45 deg Max)",
    },
    "sla_3d_print": {
        "label": "SLA 3D PRINT (Tough Resin)",
        "tolerance_mm": 0.15,
        "roughness": "Ra 3.2 um",
        "finish": "UV Post-Cured Matte",
    },
    "sls_3d_print": {
        "label": "SLS 3D PRINT (PA12 Nylon)",
        "tolerance_mm": 0.20,
        "roughness": "Ra 6.3 um",
        "finish": "Media Tumbled Matte",
    },
}


def _extract_min_wall_summary(dfm_report: dict[str, Any] | None) -> str:
    if not isinstance(dfm_report, dict):
        return "N/A"
    vals: list[float] = []
    for prep in (dfm_report.get("parts") or {}).values():
        for chk in prep.get("checks") or []:
            rid = str(chk.get("rule_id") or "")
            if rid in ("P3D-02", "CNC-04"):
                m = chk.get("measured")
                if isinstance(m, (int, float)):
                    vals.append(float(m))
            elif rid == "SM-06":
                m = chk.get("measured")
                if isinstance(m, dict) and isinstance(m.get("min_web_mm"), (int, float)):
                    vals.append(float(m["min_web_mm"]))
    if not vals:
        return "N/A"
    return f"{min(vals):.2f} mm"


def _extract_machining_setups(dfm_report: dict[str, Any] | None) -> list[str]:
    if not isinstance(dfm_report, dict):
        return []
    raw = dfm_report.get("machining_setups")
    if isinstance(raw, list) and raw:
        return [str(s).upper() for s in raw]
    for prep in (dfm_report.get("parts") or {}).values():
        s = (prep.get("summary") or {}).get("machining_setups")
        if isinstance(s, list) and s:
            return [str(x).upper() for x in s]
    return []


def _add_dim_horizontal(
    msp,
    svg_lines: list[str],
    sheet_h: float,
    x0: float,
    x1: float,
    y_ref: float,
    y_dim: float,
    text: str,
) -> None:
    """Draw a horizontal engineering dimension line with extension lines & arrowheads."""
    # Extension lines
    ext_dir = 1.0 if y_dim > y_ref else -1.0
    msp.add_line((x0, y_ref + ext_dir * 0.8), (x0, y_dim + ext_dir * 1.5), dxfattribs={"layer": "DIMS"})
    msp.add_line((x1, y_ref + ext_dir * 0.8), (x1, y_dim + ext_dir * 1.5), dxfattribs={"layer": "DIMS"})
    msp.add_line((x0, y_dim), (x1, y_dim), dxfattribs={"layer": "DIMS"})
    # Tick arrows
    ah, aw = 2.0, 0.7
    msp.add_lwpolyline([(x0 + ah, y_dim + aw), (x0, y_dim), (x0 + ah, y_dim - aw)], dxfattribs={"layer": "DIMS"})
    msp.add_lwpolyline([(x1 - ah, y_dim + aw), (x1, y_dim), (x1 - ah, y_dim - aw)], dxfattribs={"layer": "DIMS"})
    xm = 0.5 * (x0 + x1)
    msp.add_text(text, height=2.5, dxfattribs={"layer": "DIMS", "insert": (xm - len(text) * 0.8, y_dim + 1.4)})

    sy_ref = sheet_h - (y_ref + ext_dir * 0.8)
    sy_ext = sheet_h - (y_dim + ext_dir * 1.5)
    sy_dim = sheet_h - y_dim
    svg_lines.append(f'<line class="dimline" x1="{x0:.2f}" y1="{sy_ref:.2f}" x2="{x0:.2f}" y2="{sy_ext:.2f}"/>')
    svg_lines.append(f'<line class="dimline" x1="{x1:.2f}" y1="{sy_ref:.2f}" x2="{x1:.2f}" y2="{sy_ext:.2f}"/>')
    svg_lines.append(f'<line class="dimline" x1="{x0:.2f}" y1="{sy_dim:.2f}" x2="{x1:.2f}" y2="{sy_dim:.2f}"/>')
    svg_lines.append(
        f'<polygon class="dimarrow" points="{x0:.2f},{sy_dim:.2f} {x0 + ah:.2f},{sy_dim - aw:.2f} {x0 + ah:.2f},{sy_dim + aw:.2f}"/>'
    )
    svg_lines.append(
        f'<polygon class="dimarrow" points="{x1:.2f},{sy_dim:.2f} {x1 - ah:.2f},{sy_dim - aw:.2f} {x1 - ah:.2f},{sy_dim + aw:.2f}"/>'
    )
    svg_lines.append(
        f'<text class="dimtxt" text-anchor="middle" x="{xm:.2f}" y="{sy_dim - 1.5:.2f}">{xml_escape(text)}</text>'
    )


def _add_dim_vertical(
    msp,
    svg_lines: list[str],
    sheet_h: float,
    x_ref: float,
    x_dim: float,
    y0: float,
    y1: float,
    text: str,
) -> None:
    """Draw a vertical engineering dimension line with extension lines & arrowheads."""
    ext_dir = 1.0 if x_dim > x_ref else -1.0
    msp.add_line((x_ref + ext_dir * 0.8, y0), (x_dim + ext_dir * 1.5, y0), dxfattribs={"layer": "DIMS"})
    msp.add_line((x_ref + ext_dir * 0.8, y1), (x_dim + ext_dir * 1.5, y1), dxfattribs={"layer": "DIMS"})
    msp.add_line((x_dim, y0), (x_dim, y1), dxfattribs={"layer": "DIMS"})
    ah, aw = 2.0, 0.7
    msp.add_lwpolyline([(x_dim - aw, y0 + ah), (x_dim, y0), (x_dim + aw, y0 + ah)], dxfattribs={"layer": "DIMS"})
    msp.add_lwpolyline([(x_dim - aw, y1 - ah), (x_dim, y1), (x_dim + aw, y1 - ah)], dxfattribs={"layer": "DIMS"})
    ym = 0.5 * (y0 + y1)
    msp.add_text(
        text,
        height=2.5,
        dxfattribs={"layer": "DIMS", "insert": (x_dim + 1.5, ym - 1.2)},
    )

    sy0, sy1, sym = sheet_h - y0, sheet_h - y1, sheet_h - ym
    svg_lines.append(f'<line class="dimline" x1="{x_ref + ext_dir * 0.8:.2f}" y1="{sy0:.2f}" x2="{x_dim + ext_dir * 1.5:.2f}" y2="{sy0:.2f}"/>')
    svg_lines.append(f'<line class="dimline" x1="{x_ref + ext_dir * 0.8:.2f}" y1="{sy1:.2f}" x2="{x_dim + ext_dir * 1.5:.2f}" y2="{sy1:.2f}"/>')
    svg_lines.append(f'<line class="dimline" x1="{x_dim:.2f}" y1="{sy0:.2f}" x2="{x_dim:.2f}" y2="{sy1:.2f}"/>')
    svg_lines.append(
        f'<polygon class="dimarrow" points="{x_dim:.2f},{sy0:.2f} {x_dim - aw:.2f},{sy0 - ah:.2f} {x_dim + aw:.2f},{sy0 - ah:.2f}"/>'
    )
    svg_lines.append(
        f'<polygon class="dimarrow" points="{x_dim:.2f},{sy1:.2f} {x_dim - aw:.2f},{sy1 + ah:.2f} {x_dim + aw:.2f},{sy1 + ah:.2f}"/>'
    )
    svg_lines.append(
        f'<text class="dimtxt" x="{x_dim + 2.2:.2f}" y="{sym + 1.0:.2f}">{xml_escape(text)}</text>'
    )


def export_engineering_drawing(
    solids: dict[str, cq.Shape],
    contract: dict[str, Any],
    dfm_report: dict[str, Any] | None,
    process_name: str,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Generate vendor-ready 3-view 2D manufacturing drawings (``engineering_drawing.svg`` & ``.dxf``).

    Projects exact OpenCASCADE B-Rep outlines (Top +Z, Front/South -Y, Right/East +X),
    dimensions overall L x W x H with process tolerances, prints mounting hole table,
    process finish/DFM notes, and stamps an ISO/ASME title block with SHA256 traceability.
    """
    shell_solids = [
        shp for name, shp in solids.items()
        if not is_hardware_part_name(name)
    ] or list(solids.values())
    asm = shell_solids[0] if len(shell_solids) == 1 else cq.Compound.makeCompound(shell_solids)
    bb = solid_bbox_mm(asm)
    overall_l = round(bb["xmax"] - bb["xmin"], 2)
    overall_w = round(bb["ymax"] - bb["ymin"], 2)
    overall_h = round(bb["zmax"] - bb["zmin"], 2)

    pmeta = _PROCESS_DRAWING_META.get(
        process_name,
        {
            "label": process_name.upper(),
            "tolerance_mm": 0.15,
            "roughness": "Ra 3.2 um",
            "finish": "Standard Industrial Finish",
        },
    )
    tol = float(pmeta["tolerance_mm"])
    setups = _extract_machining_setups(dfm_report)
    min_wall_str = _extract_min_wall_summary(dfm_report)
    dfm_status = "PASS" if (dfm_report or {}).get("passed") else "CHECK"

    # Standard third-angle 3-view layout: Top (+Z) above Front (-Y), Right (+X) beside Front (-Y)
    views_spec = [
        ("TOP VIEW (+Z)", (0, 0, 1), (1, 0, 0)),
        ("FRONT VIEW (SOUTH -Y)", (0, -1, 0), (1, 0, 0)),
        ("RIGHT VIEW (EAST +X)", (1, 0, 0), (0, 1, 0)),
    ]
    projected = []
    for label, vdir, xdir in views_spec:
        vis, hid = _extract_hlr_segments(asm, vdir, xdir)
        vis_n, hid_n, vw, vh = _normalize_polylines(vis, hid)
        projected.append((label, vis_n, hid_n, vw, vh))

    top_v, front_v, right_v = projected
    margin = 16.0
    gap_x = 34.0
    gap_y = 28.0
    tb_h = 34.0
    notes_w = max(84.0, right_v[3] + 24.0)

    col0_w = max(top_v[3], front_v[3]) + 26.0
    col1_w = max(right_v[3] + 28.0, notes_w)
    row_bot_h = max(front_v[4], right_v[4]) + 18.0
    row_top_h = top_v[4] + 22.0

    sheet_w = round(margin * 2 + col0_w + gap_x + col1_w, 2)
    sheet_h = round(margin * 2 + tb_h + 12.0 + row_bot_h + gap_y + row_top_h, 2)

    # View origins (lower-left corner of each projected view in DXF Y-up sheet coordinates)
    front_ox = margin + 4.0
    front_oy = margin + tb_h + 16.0
    top_ox = front_ox
    top_oy = front_oy + row_bot_h + gap_y
    right_ox = margin + col0_w + gap_x
    right_oy = front_oy

    # --- DXF Setup (R2010, mm, standardized manufacturing layers) ---
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    doc.layers.add("OUTLINE", color=7)      # visible external/internal B-Rep edges
    doc.layers.add("FEATURES", color=8, linetype="DASHED")  # hidden edges & mounting hole centers
    doc.layers.add("DIMS", color=3)         # dimensions, tolerances, tables
    doc.layers.add("TITLEBLOCK", color=5)   # border & engineering title block

    # Outer drawing border
    msp.add_lwpolyline(
        [(2.0, 2.0), (sheet_w - 2.0, 2.0), (sheet_w - 2.0, sheet_h - 2.0), (2.0, sheet_h - 2.0)],
        close=True,
        dxfattribs={"layer": "TITLEBLOCK"},
    )

    svg_lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {sheet_w:.2f} {sheet_h:.2f}" '
        f'width="{sheet_w * 4:.0f}" height="{sheet_h * 4:.0f}" style="background:#0b111b">',
        "<style>"
        ".border{fill:none;stroke:#475569;stroke-width:0.55}"
        ".tbbox{fill:#111827;stroke:#475569;stroke-width:0.45}"
        ".vis{fill:none;stroke:#f8fafc;stroke-width:0.38;stroke-linecap:round;stroke-linejoin:round}"
        ".hid{fill:none;stroke:#64748b;stroke-width:0.20;stroke-dasharray:1.2,0.8}"
        ".dimline{stroke:#38bdf8;stroke-width:0.26}"
        ".dimarrow{fill:#38bdf8}"
        ".dimtxt{fill:#7dd3fc;font-family:monospace;font-size:2.7px;font-weight:bold}"
        ".vlabel{fill:#94a3b8;font-family:sans-serif;font-size:2.8px;font-weight:bold}"
        ".note{fill:#cbd5e1;font-family:monospace;font-size:2.35px}"
        ".notehdr{fill:#38bdf8;font-family:sans-serif;font-size:2.8px;font-weight:bold}"
        ".tbhdr{fill:#f8fafc;font-family:sans-serif;font-size:3.2px;font-weight:bold}"
        ".tbval{fill:#e2e8f0;font-family:monospace;font-size:2.45px}"
        ".tbkey{fill:#94a3b8;font-family:sans-serif;font-size:2.1px}"
        ".holemark{fill:none;stroke:#34d399;stroke-width:0.25}"
        "</style>",
        f'<rect class="border" x="2.00" y="2.00" width="{sheet_w - 4.0:.2f}" height="{sheet_h - 4.0:.2f}"/>',
    ]

    # Render all 3 projected views
    view_placements = [
        (top_v, top_ox, top_oy),
        (front_v, front_ox, front_oy),
        (right_v, right_ox, right_oy),
    ]
    total_vis = 0
    total_hid = 0
    for (label, vis_n, hid_n, vw, vh), ox, oy in view_placements:
        total_vis += len(vis_n)
        total_hid += len(hid_n)
        msp.add_text(label, height=2.6, dxfattribs={"layer": "DIMS", "insert": (ox, oy - 6.2)})
        svg_lines.append(
            f'<text class="vlabel" x="{ox:.2f}" y="{sheet_h - (oy - 5.2):.2f}">{xml_escape(label)}</text>'
        )
        for pl in hid_n:
            pts = [(ox + x, oy + y) for (x, y) in pl]
            if len(pts) == 2:
                msp.add_line(pts[0], pts[1], dxfattribs={"layer": "FEATURES"})
            else:
                msp.add_lwpolyline(pts, dxfattribs={"layer": "FEATURES"})
            spts = " ".join(f"{x:.2f},{sheet_h - y:.2f}" for (x, y) in pts)
            svg_lines.append(f'<polyline class="hid" points="{spts}"/>')
        for pl in vis_n:
            pts = [(ox + x, oy + y) for (x, y) in pl]
            if len(pts) == 2:
                msp.add_line(pts[0], pts[1], dxfattribs={"layer": "OUTLINE"})
            else:
                msp.add_lwpolyline(pts, dxfattribs={"layer": "OUTLINE"})
            spts = " ".join(f"{x:.2f},{sheet_h - y:.2f}" for (x, y) in pts)
            svg_lines.append(f'<polyline class="vis" points="{spts}"/>')

    # Overall L x W x H dimensions with process tolerance
    _add_dim_horizontal(
        msp, svg_lines, sheet_h,
        top_ox, top_ox + top_v[3], top_oy + top_v[4], top_oy + top_v[4] + 7.5,
        f"{overall_l:.2f} +/-{tol:.2f}",
    )
    _add_dim_vertical(
        msp, svg_lines, sheet_h,
        top_ox + top_v[3], top_ox + top_v[3] + 7.5, top_oy, top_oy + top_v[4],
        f"{overall_w:.2f} +/-{tol:.2f}",
    )
    _add_dim_vertical(
        msp, svg_lines, sheet_h,
        front_ox + front_v[3], front_ox + front_v[3] + 7.5, front_oy, front_oy + front_v[4],
        f"{overall_h:.2f} +/-{tol:.2f}",
    )
    _add_dim_horizontal(
        msp, svg_lines, sheet_h,
        right_ox, right_ox + right_v[3], right_oy + right_v[4], right_oy + right_v[4] + 7.0,
        f"{overall_w:.2f} +/-{tol:.2f}",
    )

    # Mark mounting hole crosshairs on Top view
    holes = contract.get("mounting_holes") or []
    for mh in holes:
        mx = top_ox + (float(mh["x_mm"]) - bb["xmin"])
        my = top_oy + (float(mh["y_mm"]) - bb["ymin"])
        r_mark = max(1.2, float(mh.get("diameter_mm", 2.75)) / 2.0)
        msp.add_line((mx - r_mark - 1.2, my), (mx + r_mark + 1.2, my), dxfattribs={"layer": "FEATURES"})
        msp.add_line((mx, my - r_mark - 1.2), (mx, my + r_mark + 1.2), dxfattribs={"layer": "FEATURES"})
        smy = sheet_h - my
        svg_lines.append(f'<line class="holemark" x1="{mx - r_mark - 1.2:.2f}" y1="{smy:.2f}" x2="{mx + r_mark + 1.2:.2f}" y2="{smy:.2f}"/>')
        svg_lines.append(f'<line class="holemark" x1="{mx:.2f}" y1="{smy - r_mark - 1.2:.2f}" x2="{mx:.2f}" y2="{smy + r_mark + 1.2:.2f}"/>')

    # Upper-right engineering notes & Mounting Hole Coordinate Table
    notes_x = right_ox
    notes_y_top = top_oy + top_v[4] + 6.0
    note_lines = [
        ("MANUFACTURING NOTES", True),
        (f"1. PROCESS: {pmeta['label']}", False),
        (f"2. GENERAL TOLERANCE: +/-{tol:.2f} mm (ISO 2768)", False),
        (f"3. SURFACE FINISH: {pmeta['roughness']} | {pmeta['finish']}", False),
        (f"4. MIN WALL/WEB: {min_wall_str} | DFM AUDIT: {dfm_status}", False),
    ]
    if setups:
        note_lines.append((f"5. CNC SETUPS: {' / '.join(setups)} ({len(setups)} SETUPS)", False))
    else:
        note_lines.append((f"5. OVERALL ENVELOPE: {overall_l:.2f} x {overall_w:.2f} x {overall_h:.2f} mm", False))
    note_lines.append(("", False))
    note_lines.append(("MOUNTING HOLE TABLE (PCB ORIGIN = 0,0)", True))
    note_lines.append(("ID   | X (mm)  | Y (mm)  | DIA (mm)", False))
    for mh in holes:
        note_lines.append(
            (
                f"{str(mh['id']):4s} | {float(mh['x_mm']):7.2f} | {float(mh['y_mm']):7.2f} | "
                f"DIA {float(mh['diameter_mm']):.2f} +/-{min(tol, 0.10):.2f}",
                False,
            )
        )

    cur_y = notes_y_top
    for txt, is_hdr in note_lines:
        if txt:
            msp.add_text(txt, height=2.5 if is_hdr else 2.1, dxfattribs={"layer": "DIMS", "insert": (notes_x, cur_y)})
            cls = "notehdr" if is_hdr else "note"
            svg_lines.append(f'<text class="{cls}" x="{notes_x:.2f}" y="{sheet_h - cur_y:.2f}">{xml_escape(txt)}</text>')
        cur_y -= 4.2 if is_hdr else 3.6

    # --- Standard Bottom-Right Engineering Title Block ---
    board_name = str((contract.get("source") or {}).get("board_name") or "pcb_enclosure")
    design_sha16 = str((contract.get("source") or {}).get("design_sha256") or "")[:16]
    contract_sha16 = str(contract.get("contract_sha256") or "")[:16]
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    tb_w = min(140.0, sheet_w - 8.0)
    tb_x0 = sheet_w - 2.0 - tb_w
    tb_y0 = 2.0
    tb_x1 = sheet_w - 2.0
    tb_y1 = tb_y0 + tb_h

    msp.add_lwpolyline([(tb_x0, tb_y0), (tb_x1, tb_y0), (tb_x1, tb_y1), (tb_x0, tb_y1)], close=True, dxfattribs={"layer": "TITLEBLOCK"})
    msp.add_line((tb_x0, tb_y0 + 22.0), (tb_x1, tb_y0 + 22.0), dxfattribs={"layer": "TITLEBLOCK"})
    msp.add_line((tb_x0, tb_y0 + 11.0), (tb_x1, tb_y0 + 11.0), dxfattribs={"layer": "TITLEBLOCK"})
    tb_mid_x = tb_x0 + tb_w * 0.54
    msp.add_line((tb_mid_x, tb_y0), (tb_mid_x, tb_y0 + 22.0), dxfattribs={"layer": "TITLEBLOCK"})

    tb_title = f"AI-MCAD | {board_name.upper()} ENCLOSURE"
    tb_rows = [
        (tb_x0 + 3.0, tb_y0 + 25.5, tb_title, 3.0, "tbhdr"),
        (tb_x0 + 3.0, tb_y0 + 17.5, f"PROCESS: {process_name} | TOL +/-{tol:.2f} mm", 2.2, "tbval"),
        (tb_mid_x + 3.0, tb_y0 + 17.5, f"UNITS: mm | DATE: {date_str}", 2.2, "tbval"),
        (tb_x0 + 3.0, tb_y0 + 13.0, f"SIZE: {overall_l:.2f} x {overall_w:.2f} x {overall_h:.2f} mm", 2.1, "tbkey"),
        (tb_mid_x + 3.0, tb_y0 + 13.0, f"FINISH: {pmeta['roughness']}", 2.1, "tbkey"),
        (tb_x0 + 3.0, tb_y0 + 6.5, f"DESIGN SHA256: {design_sha16}", 2.2, "tbval"),
        (tb_mid_x + 3.0, tb_y0 + 6.5, f"CONTRACT SHA256: {contract_sha16}", 2.2, "tbval"),
        (tb_x0 + 3.0, tb_y0 + 2.5, f"PROJECTION: THIRD-ANGLE (ISO) | DFM: {dfm_status}", 2.0, "tbkey"),
    ]

    svg_lines.append(
        f'<rect class="tbbox" x="{tb_x0:.2f}" y="{sheet_h - tb_y1:.2f}" width="{tb_w:.2f}" height="{tb_h:.2f}"/>'
    )
    svg_lines.append(
        f'<line class="border" x1="{tb_x0:.2f}" y1="{sheet_h - (tb_y0 + 22.0):.2f}" x2="{tb_x1:.2f}" y2="{sheet_h - (tb_y0 + 22.0):.2f}"/>'
    )
    svg_lines.append(
        f'<line class="border" x1="{tb_x0:.2f}" y1="{sheet_h - (tb_y0 + 11.0):.2f}" x2="{tb_x1:.2f}" y2="{sheet_h - (tb_y0 + 11.0):.2f}"/>'
    )
    svg_lines.append(
        f'<line class="border" x1="{tb_mid_x:.2f}" y1="{sheet_h - (tb_y0 + 22.0):.2f}" x2="{tb_mid_x:.2f}" y2="{sheet_h - tb_y0:.2f}"/>'
    )

    for tx, ty, txt, h_dxf, css_cls in tb_rows:
        msp.add_text(txt, height=h_dxf, dxfattribs={"layer": "TITLEBLOCK", "insert": (tx, ty)})
        svg_lines.append(f'<text class="{css_cls}" x="{tx:.2f}" y="{sheet_h - ty:.2f}">{xml_escape(txt)}</text>')

    svg_lines.append("</svg>")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dxf_path = out / "engineering_drawing.dxf"
    svg_path = out / "engineering_drawing.svg"
    doc.saveas(str(dxf_path))
    svg_path.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")

    return {
        "svg_path": str(svg_path),
        "dxf_path": str(dxf_path),
        "overall_dims_mm": [overall_l, overall_w, overall_h],
        "tolerance_mm": tol,
        "roughness": pmeta["roughness"],
        "machining_setups": setups,
        "views": 3,
        "visible_curves": total_vis,
        "hidden_curves": total_hid,
        "mounting_holes": len(holes),
        "board_name": board_name,
        "process": process_name,
        "design_sha256_prefix": design_sha16,
        "contract_sha256_prefix": contract_sha16,
        "date_utc": date_str,
    }
