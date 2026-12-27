"""AI-native Declarative Structural IR (MCAD-IR/1).

Replaces mouse-driven 2D sketches and brittle topological picking with
semantic constraints bound directly to a PCB ``mechanical_contract.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contract import canonical_json_bytes, verify_contract_sha256
from .hardware import select_fastener_spec

IR_SCHEMA = "ai-mcad/design/1.0"
VALID_PROCESSES = ("fdm_3d_print", "sla_3d_print", "sls_3d_print", "cnc_3axis", "sheet_metal")


def validate_ir(ir: dict[str, Any], contract: dict[str, Any] | None = None) -> list[str]:
    """Validate declarative MCAD-IR/1 structure and optional contract SHA256 binding."""
    errors: list[str] = []
    if ir.get("schema") != IR_SCHEMA:
        errors.append(f"Expected schema {IR_SCHEMA!r}, got {ir.get('schema')!r}")

    proc = ir.get("process")
    if proc not in VALID_PROCESSES:
        errors.append(f"Unsupported process {proc!r}; must be one of {VALID_PROCESSES}")

    enc = ir.get("enclosure")
    if not isinstance(enc, dict):
        errors.append("Missing 'enclosure' constraint block")
    else:
        for k in ("wall_thickness_mm", "pcb_xy_clearance_mm", "bottom_clearance_mm", "top_clearance_mm"):
            v = enc.get(k)
            if not isinstance(v, (int, float)) or v <= 0:
                errors.append(f"enclosure.{k} must be a positive number, got {v!r}")

    if contract is not None:
        if not verify_contract_sha256(contract):
            errors.append("Supplied mechanical contract failed SHA256 verification")
        expected_sha = (ir.get("contract_ref") or {}).get("contract_sha256")
        if expected_sha and expected_sha != contract.get("contract_sha256"):
            errors.append(
                f"IR contract_sha256 mismatch: IR expects {expected_sha[:12]}..., "
                f"contract has {str(contract.get('contract_sha256'))[:12]}..."
            )
    return errors


def _default_ports_ir(contract: dict[str, Any], process: str) -> list[dict[str, Any]]:
    ports_ir: list[dict[str, Any]] = []
    max_top_z = float((contract.get("height_limits") or {}).get("max_top_z_mm", 20.0))
    top_clr_default = 5.0 if process == "sheet_metal" else 1.6
    for p in contract.get("ports", []):
        cat = p["category"]
        direction = p["direction"]
        clearance = float(p.get("recommended_clearance_mm", 0.8))
        combined_u = f"{p.get('id', '')} {p.get('package_kind', '')} {p.get('mpn', '')}".upper()
        is_exposed_top_header = (
            cat == "header"
            and direction == "top"
            and (
                p["opening_size_mm"][0] >= 15.0
                or p["opening_size_mm"][1] >= 15.0
                or any(tok in combined_u for tok in ("SWD", "JTAG", "DEBUG", "PROG"))
                or (float(p["bbox_mm"]["zmax"]) + 4.5 > max_top_z + top_clr_default)
            )
        )
        if is_exposed_top_header:
            clearance = 1.2 if max(p["opening_size_mm"]) >= 15.0 else 0.9
        elif cat == "header" and direction in ("east", "west", "north", "south"):
            clearance = 0.50
        elif cat == "shielded_io":
            prof = p.get("opening_profile") or {}
            if process == "cnc_3axis":
                clearance = 0.40 if prof.get("shape") in ("stadium", "trapezoid") else 0.50
            else:
                clearance = 0.40
        elif cat == "card_slot":
            clearance = 0.8

        style = "cutout"
        if cat == "button" and process.endswith("3d_print") and direction in ("east", "west", "north", "south"):
            style = "cantilever_button"
        elif cat == "led":
            style = "viewport"
        elif cat == "ribbon_fpc" and direction == "top":
            style = "ribbon_slot"
        elif cat == "header" and direction == "top":
            # Expose large external headers (e.g. 40-pin GPIO), debug/SWD headers, or tall pin
            # headers that cannot fit a 4.5 mm internal plug under the roof; compact low-profile
            # internal JST headers remain covered with verified vertical mating plug clearance.
            if is_exposed_top_header:
                style = "header_slot"
            else:
                style = "internal_clearance"

        entry: dict[str, Any] = {
            "port_id": p["id"],
            "direction": direction,
            "category": cat,
            "style": style,
            "clearance_mm": round(clearance, 3),
        }
        if p.get("mating_orientation") is not None:
            entry["mating_orientation"] = p["mating_orientation"]
        if p.get("tool_access_direction") is not None and p.get("tool_access_bbox_mm") is not None:
            entry["tool_access_direction"] = p["tool_access_direction"]
            entry["tool_access_bbox_mm"] = dict(p["tool_access_bbox_mm"])
            entry["tool_access_style"] = "screwdriver_window"
        if style == "internal_clearance":
            entry["mating_clearance_z_mm"] = 4.5
        if process == "cnc_3axis":
            entry["corner_radius_mm"] = 1.6
        ports_ir.append(entry)
    return ports_ir


def propose_enclosure_ir(
    contract: dict[str, Any],
    process: str,
    design_name: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a process-appropriate declarative MCAD-IR/1 document from a PCB contract."""
    if process not in VALID_PROCESSES:
        raise ValueError(f"Unsupported process: {process}")
    if not verify_contract_sha256(contract):
        raise ValueError("Cannot propose IR from a contract with invalid SHA256")

    board_name = design_name or f"{contract['source']['board_name']}-{process}"
    bt = float(contract["board"]["thickness_mm"])
    max_bot = float(contract["height_limits"]["max_bottom_height_mm"])
    max_top = float(contract["height_limits"]["max_top_height_mm"])

    primary_thermals = [t for t in contract.get("thermal_sources", []) if t.get("priority") == "primary"]
    rf_zones = contract.get("rf_keepouts", [])
    fspec = select_fastener_spec(contract.get("mounting_holes") or [])

    if process.endswith("3d_print"):
        sub = process.split("_")[0].upper()
        min_wall = 1.2 if sub == "FDM" else 0.8
        ir: dict[str, Any] = {
            "schema": IR_SCHEMA,
            "name": board_name,
            "process": process,
            "contract_ref": {
                "board_name": contract["source"]["board_name"],
                "design_path": contract["source"]["design_path"],
                "contract_sha256": contract["contract_sha256"],
            },
            "material": {
                "name": "PETG-CF" if sub == "FDM" else ("Tough-Resin" if sub == "SLA" else "PA12-Nylon"),
                "density_g_cm3": 1.27 if sub == "FDM" else 1.15,
                "nozzle_mm": 0.4,
                "layer_height_mm": 0.2,
            },
            "enclosure": {
                "architecture": "dual_shell_flush",
                "seam_style": "internal_flush",
                "wall_thickness_mm": 1.65,
                "floor_thickness_mm": 2.4,
                "roof_thickness_mm": 2.4,
                "pcb_xy_clearance_mm": 0.45,
                "bottom_clearance_mm": round(max(3.6, max_bot + 1.8), 2),
                "top_clearance_mm": round(max(1.6, 1.6), 2),
                "split_z_mm": round(bt + 3.8, 2),
                "outer_corner_radius_mm": 3.0,
                "inner_corner_radius_mm": 1.0,
                "interlock_lip_height_mm": 0.0,
                "interlock_radial_gap_mm": 0.2,
            },
            "mounting": {
                "bind": "all_contract_mounting_holes",
                "fastener": fspec["nominal"],
                "bottom_boss_od_mm": fspec["bottom_boss_od_mm"],
                "heat_set_insert_bore_mm": fspec["insert_bore_mm"],
                "heat_set_insert_depth_mm": fspec["insert_depth_mm"],
                "top_boss_od_mm": fspec["top_boss_od_mm"],
                "screw_clearance_bore_mm": fspec["clearance_bore_mm"],
                "countersink_diameter_mm": fspec["countersink_diameter_mm"],
                "pcb_seat_gap_mm": 0.05,
            },
            "ports": _default_ports_ir(contract, process),
            "features": {
                "cantilever_button": {
                    "enabled": any(
                        p["category"] == "button" and p.get("direction") in ("east", "west", "north", "south")
                        for p in contract.get("ports", [])
                    ),
                    "beam_width_mm": 3.4,
                    "relief_slot_mm": 0.9,
                    "actuation_gap_mm": 0.35,
                    "external_nub_mm": 1.2,
                },
                "vent_grille": {
                    "enabled": True,
                    "slot_width_mm": 2.4,
                    "slot_pitch_mm": 4.8,
                    "slot_length_mm": 12.0,
                    "margin_from_features_mm": 2.5,
                },
            },
            "dfm_policy": {
                "require_watertight": True,
                "min_wall_thickness_mm": min_wall,
                "max_overhang_angle_deg": 45.0,
                "max_bridge_span_mm": 15.0,
                "max_overhang_area_mm2": 1.0,
            },
        }

    elif process == "cnc_3axis":
        dir_to_setup = {"east": "+x", "west": "-x", "north": "+y", "south": "-y"}
        cnc_setups = ["+z", "-z"]
        for p in contract.get("ports", []):
            prof = p.get("opening_profile") or {}
            pdir = str(p.get("direction") or "")
            if prof.get("shape") in ("stadium", "trapezoid") and pdir in dir_to_setup:
                setup = dir_to_setup[pdir]
                if setup not in cnc_setups:
                    cnc_setups.append(setup)
        has_side_milling = len(cnc_setups) > 2

        ir = {
            "schema": IR_SCHEMA,
            "name": board_name,
            "process": "cnc_3axis",
            "contract_ref": {
                "board_name": contract["source"]["board_name"],
                "design_path": contract["source"]["design_path"],
                "contract_sha256": contract["contract_sha256"],
            },
            "material": {
                "name": "AL 6061-T6",
                "density_g_cm3": 2.70,
                "thermal_conductivity_w_mk": 167.0,
                "anodize": "Type II Black/Space-Gray",
            },
            "machining": {
                "axes": "3+2" if has_side_milling else 3,
                "setups": [s.upper() for s in cnc_setups],
                "min_endmill_diameter_mm": 3.0,
                "min_internal_corner_radius_mm": 1.5,
                "side_milling_min_endmill_diameter_mm": 0.8 if has_side_milling else 3.0,
                "fin_endmill_diameter_mm": 3.0,
            },
            "enclosure": {
                "architecture": "unibody_thermal_armor_3plus2" if has_side_milling else "thermal_armor_two_piece",
                "wall_thickness_mm": 1.7,
                "floor_thickness_mm": 2.5,
                "roof_base_thickness_mm": 3.0,
                "pcb_xy_clearance_mm": 0.45,
                "bottom_clearance_mm": round(max(3.0, max_bot + 1.15), 2),
                "top_clearance_mm": 1.6,
                "split_z_mm": 0.15 if has_side_milling else round(bt + 0.05, 2),
                "outer_corner_radius_mm": 3.5,
                "inner_corner_radius_mm": 1.6,
            },
            "mounting": {
                "bind": "all_contract_mounting_holes",
                "fastener": fspec["nominal"],
                "bottom_boss_od_mm": fspec["cnc_bottom_boss_od_mm"],
                "bottom_thread_pilot_mm": fspec["pilot_bore_mm"],
                "top_boss_od_mm": fspec["cnc_top_boss_od_mm"],
                "screw_clearance_bore_mm": fspec["clearance_bore_mm"],
                "pcb_seat_gap_mm": 0.05,
            },
            "thermal_interfaces": [
                {
                    "target_id": t["id"],
                    "thermal_pad_gap_mm": float(t.get("recommended_thermal_pad_gap_mm", 0.5)),
                    "corner_radius_mm": 1.6,
                    "contact_zone_mm": t["contact_zone_mm"],
                    "target_top_z_mm": t["top_z_mm"],
                }
                for t in primary_thermals
            ],
            "rf_windows": [
                {
                    "target_id": r["id"],
                    "window_mm": r["keepout_window_mm"],
                    "corner_radius_mm": 1.8,
                }
                for r in rf_zones
            ],
            "ports": _default_ports_ir(contract, process),
            "features": {
                "heatsink_fins": {
                    "enabled": True,
                    "fin_height_mm": 4.5,
                    "fin_thickness_mm": 1.6,
                    "channel_width_mm": 3.2,
                    "orientation": "x",
                    "margin_from_cutouts_mm": 1.8,
                },
            },
            "dfm_policy": {
                "machining_setups": cnc_setups,
                "min_internal_corner_radius_mm": 1.5,
                "side_milling_min_corner_radius_mm": 0.40,
                "side_port_chamfer_mm": 0.25,
                "max_cavity_aspect_ratio": 4.0,
                "forbid_3axis_undercuts": True,
                "min_wall_thickness_mm": 1.5,
                "min_fin_thickness_mm": 1.0,
            },
        }

    else:  # sheet_metal
        # Compute board XY inset from bends so EVERY mounting hole and port cutout
        # satisfies hole-to-bend-tangent >= 2*t + R_i = 3.0 mm
        t_mm = 1.0
        r_i = 1.0
        ir = {
            "schema": IR_SCHEMA,
            "name": board_name,
            "process": "sheet_metal",
            "contract_ref": {
                "board_name": contract["source"]["board_name"],
                "design_path": contract["source"]["design_path"],
                "contract_sha256": contract["contract_sha256"],
            },
            "material": {
                "name": "AL 5052-H32",
                "density_g_cm3": 2.68,
                "thickness_mm": t_mm,
                "bend_radius_mm": r_i,
                "k_factor": 0.42,
            },
            "enclosure": {
                "architecture": "folded_base_and_u_cover",
                "wall_thickness_mm": t_mm,
                "pcb_xy_clearance_mm": 3.6,
                "bottom_clearance_mm": round(max(6.5, max_bot + 4.65), 2),
                "top_clearance_mm": 5.0,
                "split_z_mm": round(bt + 1.4, 2),
                "base_flange_height_mm": 9.0,
                "cover_overlap_mm": 1.2,
                "bend_relief_width_mm": 1.6,
                "bend_relief_depth_mm": 2.6,
            },
            "mounting": {
                "bind": "all_contract_mounting_holes",
                "fastener": f"{fspec['nominal']}_PEM_STANDOFF",
                "standoff_od_mm": fspec["standoff_od_mm"],
                "base_hole_diameter_mm": fspec["clearance_bore_mm"],
                "pcb_seat_gap_mm": 0.05,
            },
            "rf_windows": [
                {
                    "target_id": r["id"],
                    "window_mm": r["keepout_window_mm"],
                    "corner_radius_mm": 1.5,
                }
                for r in rf_zones
            ],
            "ports": _default_ports_ir(contract, process),
            "features": {
                "vent_grille": {
                    "enabled": True,
                    "slot_width_mm": 2.4,
                    "slot_pitch_mm": 5.0,
                    "slot_length_mm": 14.0,
                },
            },
            "dfm_policy": {
                "min_bend_radius_to_thickness": 1.0,
                "min_flange_length_mm": 5.0,
                "min_hole_to_bend_mm": 3.0,
                "require_bend_relief": True,
                "min_relief_width_mm": 1.0,
                "min_relief_depth_mm": 2.0,
                "min_hole_diameter_mm": 1.0,
                "min_web_thickness_mm": 1.5,
            },
        }

    if overrides:
        _deep_merge(ir, overrides)
    return ir


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> None:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def save_ir(ir: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ir, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_ir(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
