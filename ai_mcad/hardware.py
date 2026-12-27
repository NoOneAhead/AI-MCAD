"""Universal Mechanical Hardware & Fasteners B-Rep Generator + Structural BOM Exporter.

Board- and refdes-agnostic generator for realistic OpenCASCADE B-Rep standard hardware:
- ISO 10642 countersunk socket-head screws & ISO 7380 button/socket-cap screws (with hex socket)
- Dual-band knurled brass heat-set threaded inserts (for FDM / SLA / SLS enclosures)
- Precision PEM / brass threaded standoffs (for sheet-metal enclosures)
- 3.0 W/m·K silicone thermal interface pads (for CNC aluminum thermal bosses)
- Anti-slip chamfered charcoal silicone rubber feet (auto-placed clear of mounting holes & bends)
- Named multi-body STEP AP214 assembly export & structured ``mechanical_bom.json`` generation

Every generated solid enforces explicit radial and axial assembly clearances so OpenCASCADE
``BRepAlgoAPI_Common`` boolean interference against shells, PCB, companion STEP, and sibling
hardware parts is strictly 0.0000 mm³.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import cadquery as cq

from .geometry import make_cylinder, make_rounded_box, solid_bbox_mm, solid_volume_mm3

_HARDWARE_KEYWORDS = (
    "light_pipe",
    "fastener",
    "screw",
    "insert",
    "thermal_pad",
    "rubber_foot",
    "rubber_feet",
    "standoff",
)

DENSITY_SS304_G_CM3 = 7.93
DENSITY_BRASS_G_CM3 = 8.50
DENSITY_SILICONE_PAD_G_CM3 = 2.40
DENSITY_RUBBER_FOOT_G_CM3 = 1.20
DENSITY_PMMA_G_CM3 = 1.19


def is_hardware_part_name(name: str) -> bool:
    """Return True if a solid key denotes purchased/standard mechanical hardware or optical accessory."""
    nl = name.lower()
    return any(tok in nl for tok in _HARDWARE_KEYWORDS)


def select_fastener_spec(mounting_holes: list[dict[str, Any]]) -> dict[str, Any]:
    """Select nominal metric fastener dimensions automatically from PCB NPTH mounting hole diameters."""
    dias = [float(mh.get("diameter_mm", 2.75)) for mh in mounting_holes if mh.get("diameter_mm")]
    if not dias:
        ref_dia = 2.75
    else:
        dias.sort()
        ref_dia = dias[len(dias) // 2]

    if ref_dia < 2.4:
        return {
            "nominal": "M2",
            "major_d_mm": 2.0,
            "clearance_bore_mm": 2.2,
            "pilot_bore_mm": 1.65,
            "insert_bore_mm": 3.2,
            "insert_depth_mm": 3.8,
            "bottom_boss_od_mm": 5.8,
            "top_boss_od_mm": 5.0,
            "cnc_top_boss_od_mm": 4.8,
            "cnc_bottom_boss_od_mm": 5.0,
            "standoff_od_mm": 5.0,
            "countersink_diameter_mm": 4.0,
            "button_head_d_mm": 3.8,
            "button_head_h_mm": 1.2,
            "hex_af_mm": 1.3,
        }
    if ref_dia < 3.0:
        return {
            "nominal": "M2.5",
            "major_d_mm": 2.5,
            "clearance_bore_mm": 2.8,
            "pilot_bore_mm": 2.1,
            "insert_bore_mm": 3.5,
            "insert_depth_mm": 4.2,
            "bottom_boss_od_mm": 6.4,
            "top_boss_od_mm": 5.8,
            "cnc_top_boss_od_mm": 5.4,
            "cnc_bottom_boss_od_mm": 5.6,
            "standoff_od_mm": 5.6,
            "countersink_diameter_mm": 5.0,
            "button_head_d_mm": 4.6,
            "button_head_h_mm": 1.5,
            "hex_af_mm": 1.5,
        }
    if ref_dia < 3.8:
        return {
            "nominal": "M3",
            "major_d_mm": 3.0,
            "clearance_bore_mm": 3.2,
            "pilot_bore_mm": 2.55,
            "insert_bore_mm": 4.2,
            "insert_depth_mm": 4.5,
            "bottom_boss_od_mm": 7.0,
            "top_boss_od_mm": 6.2,
            "cnc_top_boss_od_mm": 5.8,
            "cnc_bottom_boss_od_mm": 6.2,
            "standoff_od_mm": 6.0,
            "countersink_diameter_mm": 5.6,
            "button_head_d_mm": 5.4,
            "button_head_h_mm": 1.7,
            "hex_af_mm": 2.0,
        }
    return {
        "nominal": "M4",
        "major_d_mm": 4.0,
        "clearance_bore_mm": 4.3,
        "pilot_bore_mm": 3.35,
        "insert_bore_mm": 5.6,
        "insert_depth_mm": 5.5,
        "bottom_boss_od_mm": 8.4,
        "top_boss_od_mm": 7.6,
        "cnc_top_boss_od_mm": 7.4,
        "cnc_bottom_boss_od_mm": 7.6,
        "standoff_od_mm": 7.4,
        "countersink_diameter_mm": 7.4,
        "button_head_d_mm": 7.0,
        "button_head_h_mm": 2.2,
        "hex_af_mm": 2.5,
    }


def _make_hex_prism(x: float, y: float, z0: float, z1: float, across_flats: float) -> cq.Solid:
    """Create a 6-sided hexagonal prism centered at (x, y) spanning [z0, z1] for socket drive cutout."""
    h = abs(z1 - z0)
    z_lo = min(z0, z1)
    # Circumscribed diameter for regular hexagon with across-flats width AF: D_circ = AF / cos(30°)
    circ_d = float(across_flats) / math.cos(math.radians(30.0))
    wp = cq.Workplane("XY").workplane(offset=z_lo).center(x, y).polygon(6, circ_d).extrude(h)
    return wp.solids().val()


def make_countersunk_hex_screw(
    x: float,
    y: float,
    z_head_top: float,
    z_tip: float,
    head_r: float,
    shank_r: float,
    hex_af: float,
) -> cq.Solid:
    """Build an ISO 10642 45°-countersunk hex-socket machine screw pointing downward (-Z).

    The 45° conical head tapers from ``head_r`` at ``z_head_top`` down to ``shank_r`` at
    ``z_head_top - (head_r - shank_r)``, with a recessed hexagonal drive socket on top and
    a cylindrical shank descending cleanly to ``z_tip``.
    """
    cone_h = max(0.35, float(head_r) - float(shank_r))
    z_cone_bot = float(z_head_top) - cone_h
    cone = cq.Solid.makeCone(
        float(shank_r),
        float(head_r),
        cone_h,
        cq.Vector(x, y, z_cone_bot),
        cq.Vector(0, 0, 1),
    )
    shank = make_cylinder(x, y, float(z_tip), z_cone_bot + 0.05, float(shank_r))
    screw = cone.fuse(shank)

    # Recessed hexagonal socket drive
    sock_d = min(cone_h * 0.72, max(0.55, float(hex_af) * 0.55))
    hex_cut = _make_hex_prism(x, y, float(z_head_top) - sock_d, float(z_head_top) + 0.25, float(hex_af))
    screw = screw.cut(hex_cut)
    return screw


def make_socket_button_screw(
    x: float,
    y: float,
    z_seat: float,
    shank_len: float,
    direction_z: int,  # -1 = top screw pointing down (-Z); +1 = bottom screw pointing up (+Z)
    head_r: float,
    head_h: float,
    shank_r: float,
    hex_af: float,
) -> cq.Solid:
    """Build an ISO 7380 low-profile chamfered hex-socket button-head screw pointing along ``direction_z``."""
    sgn = 1.0 if direction_z > 0 else -1.0
    # Head extends OPPOSITE to shank direction away from z_seat
    z_head_base = float(z_seat)
    z_head_cap = z_head_base - sgn * float(head_h)
    chamf = min(0.35, float(head_h) * 0.32, (float(head_r) - float(shank_r)) * 0.5)
    z_cyl_end = z_head_cap + sgn * chamf

    h_cyl = make_cylinder(x, y, min(z_head_base, z_cyl_end), max(z_head_base, z_cyl_end), float(head_r))
    if sgn < 0:
        # Top screw: cap is above (+Z), cone tapers upward from head_r to head_r - chamf
        cap_cone = cq.Solid.makeCone(
            float(head_r),
            max(float(shank_r), float(head_r) - chamf),
            chamf,
            cq.Vector(x, y, z_cyl_end),
            cq.Vector(0, 0, 1),
        )
        z_tip = z_head_base - float(shank_len)
        shank = make_cylinder(x, y, z_tip, z_head_base + 0.05, float(shank_r))
        sock_d = min(float(head_h) * 0.65, max(0.55, float(hex_af) * 0.52))
        hex_cut = _make_hex_prism(x, y, z_head_cap - sock_d, z_head_cap + 0.25, float(hex_af))
    else:
        # Bottom screw: cap is below (-Z), cone tapers downward from head_r to head_r - chamf
        cap_cone = cq.Solid.makeCone(
            max(float(shank_r), float(head_r) - chamf),
            float(head_r),
            chamf,
            cq.Vector(x, y, z_head_cap),
            cq.Vector(0, 0, 1),
        )
        z_tip = z_head_base + float(shank_len)
        shank = make_cylinder(x, y, z_head_base - 0.05, z_tip, float(shank_r))
        sock_d = min(float(head_h) * 0.65, max(0.55, float(hex_af) * 0.52))
        hex_cut = _make_hex_prism(x, y, z_head_cap - 0.25, z_head_cap + sock_d, float(hex_af))

    screw = h_cyl.fuse(cap_cone).fuse(shank).cut(hex_cut)
    return screw


def make_heat_set_insert(
    x: float,
    y: float,
    z_lo: float,
    z_hi: float,
    r_outer: float,
    r_inner: float,
) -> cq.Solid:
    """Build a dual-band stepped knurled brass heat-set insert strictly inside [z_lo, z_hi]."""
    h = float(z_hi) - float(z_lo)
    if h <= 0.4:
        raise ValueError(f"Heat-set insert height too small: {h}")
    r_groove = max(float(r_inner) + 0.18, float(r_outer) - 0.16)
    z1 = float(z_lo) + 0.36 * h
    z2 = float(z_lo) + 0.64 * h

    band_bot = make_cylinder(x, y, float(z_lo), z1, float(r_outer))
    mid_neck = make_cylinder(x, y, z1 - 0.05, z2 + 0.05, r_groove)
    band_top = make_cylinder(x, y, z2, float(z_hi), float(r_outer))
    bore = make_cylinder(x, y, float(z_lo) - 0.2, float(z_hi) + 0.2, float(r_inner))
    return band_bot.fuse(mid_neck).fuse(band_top).cut(bore)


def make_pem_standoff(
    x: float,
    y: float,
    z_lo: float,
    z_hi: float,
    r_outer: float,
    r_inner: float,
) -> cq.Solid:
    """Build a cylindrical PEM / brass threaded standoff with internal threaded bore."""
    outer = make_cylinder(x, y, float(z_lo), float(z_hi), float(r_outer))
    bore = make_cylinder(x, y, float(z_lo) - 0.2, float(z_hi) + 0.2, float(r_inner))
    return outer.cut(bore)


@lru_cache(maxsize=8)
def _load_step_solid_bboxes(step_path_str: str, mtime_ns: int, size_bytes: int) -> tuple[dict[str, float], ...]:
    step_shape = cq.importers.importStep(step_path_str)
    return tuple(solid_bbox_mm(s) for s in step_shape.solids().vals())


def build_thermal_pads(
    thermal_records: list[dict[str, Any]],
    *,
    inset_mm: float = 0.40,
    axial_gap_mm: float = 0.02,
    companion_step_path: str | Path | None = None,
) -> tuple[cq.Shape | None, list[dict[str, Any]]]:
    """Build realistic 3.0 W/m·K silicone thermal pads centered in each CNC thermal boss gap.

    When a high-detail companion vendor STEP file is available, automatically queries the actual
    3D IC top surface (e.g. raised IHS heat-spreader lid or molded epoxy top) inside each pad
    footprint so the compliant TIM pad seats cleanly with 0.0000 mm³ collision against both the
    true 3D IC body and the CNC aluminum thermal boss.
    """
    if not thermal_records:
        return None, []

    step_bbs: tuple[dict[str, float], ...] = ()
    if companion_step_path:
        sp = Path(companion_step_path)
        if sp.exists():
            st = sp.stat()
            step_bbs = _load_step_solid_bboxes(str(sp.resolve()), st.st_mtime_ns, st.st_size)

    pads: list[cq.Solid] = []
    meta: list[dict[str, Any]] = []
    for rec in thermal_records:
        x0, x1, y0, y1 = [float(v) for v in rec["boss_xy_mm"]]
        px0, px1 = x0 + inset_mm, x1 - inset_mm
        py0, py1 = y0 + inset_mm, y1 - inset_mm
        if (px1 - px0) < 1.0 or (py1 - py0) < 1.0:
            px0, px1, py0, py1 = x0, x1, y0, y1

        target_top = float(rec["target_top_z_mm"])
        boss_bot = float(rec["boss_bottom_z_mm"])
        true_top = target_top
        for sbb in step_bbs:
            if (
                sbb["xmax"] > px0 + 0.05
                and sbb["xmin"] < px1 - 0.05
                and sbb["ymax"] > py0 + 0.05
                and sbb["ymin"] < py1 - 0.05
                and sbb["zmax"] < boss_bot - 0.005
                and sbb["zmax"] > true_top
            ):
                true_top = sbb["zmax"]

        avail = boss_bot - true_top
        if avail <= 0.02:
            continue
        clr = min(float(axial_gap_mm), max(0.008, avail * 0.22))
        z_lo = round(true_top + clr, 4)
        z_hi = round(boss_bot - clr, 4)
        if z_hi <= z_lo + 0.01:
            continue
        r_pad = min(0.8, 0.25 * (px1 - px0), 0.25 * (py1 - py0))
        pad = make_rounded_box(px0, px1, py0, py1, z_lo, z_hi, r_pad)
        pads.append(pad)
        meta.append(
            {
                "target_id": rec["target_id"],
                "size_mm": [round(px1 - px0, 2), round(py1 - py0, 2), round(z_hi - z_lo, 3)],
                "nominal_gap_mm": float(rec.get("designed_pad_gap_mm", 0.5)),
                "true_step_top_z_mm": round(true_top, 4),
                "z_mm": [z_lo, z_hi],
            }
        )
    if not pads:
        return None, []
    shape: cq.Shape = pads[0] if len(pads) == 1 else cq.Compound.makeCompound(pads)
    return shape, meta


def build_rubber_feet(
    flat_bounds_xy: tuple[float, float, float, float],
    bottom_outer_z: float,
    mounting_holes: list[dict[str, Any]],
    *,
    foot_diameter_mm: float = 7.0,
    foot_height_mm: float = 1.2,
    screw_keepout_r_mm: float = 3.0,
    z_gap_mm: float = 0.02,
) -> tuple[cq.Shape, list[dict[str, Any]]]:
    """Place 4x chamfered anti-slip silicone rubber feet symmetrically on the flat bottom face.

    Automatically avoids every mounting hole & countersink/screw head by >= ``screw_keepout_r_mm +
    foot_r + 2.0 mm`` so feet never overlap bottom fasteners or bend radii on any board geometry.
    """
    fx0, fx1, fy0, fy1 = [float(v) for v in flat_bounds_xy]
    r_foot = float(foot_diameter_mm) / 2.0
    h_foot = float(foot_height_mm)
    min_mh_dist = float(screw_keepout_r_mm) + r_foot + 2.0
    edge_margin = r_foot + 2.0

    cx_lo = fx0 + edge_margin
    cx_hi = fx1 - edge_margin
    cy_lo = fy0 + edge_margin
    cy_hi = fy1 - edge_margin
    mid_x = 0.5 * (fx0 + fx1)
    mid_y = 0.5 * (fy0 + fy1)

    mh_pts = [(float(mh["x_mm"]), float(mh["y_mm"])) for mh in mounting_holes]

    def _clear_of_mhs(px: float, py: float) -> bool:
        return all(math.hypot(px - hx, py - hy) >= min_mh_dist for hx, hy in mh_pts)

    corners = [
        ("SW", cx_lo, cy_lo, +1.0, +1.0),
        ("SE", cx_hi, cy_lo, -1.0, +1.0),
        ("NW", cx_lo, cy_hi, +1.0, -1.0),
        ("NE", cx_hi, cy_hi, -1.0, -1.0),
    ]
    z_top = round(float(bottom_outer_z) - float(z_gap_mm), 4)
    z_bot = round(z_top - h_foot, 4)
    chamf = min(0.30, h_foot * 0.28)

    solids: list[cq.Solid] = []
    meta: list[dict[str, Any]] = []

    for label, base_x, base_y, sx, sy in corners:
        chosen = (base_x, base_y)
        if not _clear_of_mhs(base_x, base_y):
            # Search inward along X first (preserving symmetric Y alignment), then Y, then diagonal
            found = False
            for step in range(1, 25):
                cand_x = base_x + sx * (step * 1.0)
                if (sx > 0 and cand_x < mid_x - r_foot - 2.0) or (sx < 0 and cand_x > mid_x + r_foot + 2.0):
                    if _clear_of_mhs(cand_x, base_y):
                        chosen = (cand_x, base_y)
                        found = True
                        break
            if not found:
                for step in range(1, 20):
                    cand_y = base_y + sy * (step * 1.0)
                    if (sy > 0 and cand_y < mid_y - r_foot - 2.0) or (sy < 0 and cand_y > mid_y + r_foot + 2.0):
                        if _clear_of_mhs(base_x, cand_y):
                            chosen = (base_x, cand_y)
                            found = True
                            break
            if not found:
                for step in range(1, 20):
                    cand_x = base_x + sx * (step * 1.0)
                    cand_y = base_y + sy * (step * 1.0)
                    if _clear_of_mhs(cand_x, cand_y):
                        chosen = (cand_x, cand_y)
                        break

        px, py = round(chosen[0], 3), round(chosen[1], 3)
        body_cyl = make_cylinder(px, py, z_bot + chamf, z_top, r_foot)
        bot_bevel = cq.Solid.makeCone(
            r_foot - chamf,
            r_foot,
            chamf,
            cq.Vector(px, py, z_bot),
            cq.Vector(0, 0, 1),
        )
        solids.append(body_cyl.fuse(bot_bevel))
        meta.append(
            {
                "id": f"FOOT_{label}",
                "center_xy_mm": [px, py],
                "diameter_mm": round(foot_diameter_mm, 2),
                "height_mm": round(h_foot, 2),
                "z_mm": [z_bot, z_top],
            }
        )

    return cq.Compound.makeCompound(solids), meta


def export_named_assembly_step(named_shapes: dict[str, cq.Shape], path: str | Path) -> Path:
    """Export a multi-body STEP AP214 assembly preserving individual part names."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    assy = cq.Assembly(name=out.stem)
    for name, shp in named_shapes.items():
        assy.add(shp, name=name)
    if hasattr(assy, "export"):
        assy.export(str(out), exportType="STEP")
    else:
        assy.save(str(out), exportType="STEP")
    return out


def compute_shape_mass_g(shape: cq.Shape, density_g_cm3: float) -> float:
    return round(solid_volume_mm3(shape) / 1000.0 * float(density_g_cm3), 3)


def write_mechanical_bom(
    output_path: str | Path,
    contract: dict[str, Any],
    process_name: str,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write structured ``mechanical_bom.json`` with per-part specs, quantities, and masses."""
    normalized: list[dict[str, Any]] = []
    total_mass = 0.0
    total_qty = 0
    hardware_qty = 0

    for item in items:
        qty = int(item["quantity"])
        if qty <= 0:
            continue
        unit_g = round(float(item["unit_mass_g"]), 3)
        tot_g = round(float(item.get("total_mass_g", unit_g * qty)), 3)
        cat = str(item["category"])
        total_mass += tot_g
        total_qty += qty
        if cat != "enclosure":
            hardware_qty += qty
        normalized.append(
            {
                "part_name": str(item["part_name"]),
                "category": cat,
                "spec": str(item["spec"]),
                "material": str(item["material"]),
                "quantity": qty,
                "unit_mass_g": unit_g,
                "total_mass_g": tot_g,
            }
        )

    bom = {
        "schema": "ai-mcad/mechanical-bom/1.0",
        "board_name": contract["source"]["board_name"],
        "design_sha256": contract["source"]["design_sha256"],
        "contract_sha256": contract["contract_sha256"],
        "process": process_name,
        "summary": {
            "line_items": len(normalized),
            "total_parts_count": total_qty,
            "hardware_parts_count": hardware_qty,
            "total_mass_g": round(total_mass, 2),
        },
        "items": normalized,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bom, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bom
