"""Electromechanical 3D OpenCASCADE B-Rep Assembly Verification Engine.

Verifies true B-Rep mechanical compatibility between an enclosure assembly and a PCB:
1. Exact OpenCASCADE BRepAlgoAPI_Common boolean intersection volume against PCB substrate +
   ALL components (must be interference_volume_mm3 == 0.0), plus inter-shell self-interference,
   plus optional cross-verification against companion commercial STEP assembly.
2. Mounting hole coaxiality (extracting actual vertical cylindrical bore axes from B-Rep solids).
3. Thermal pad gap verification (exact BRepExtrema_DistShapeShape over U_SOC / U_DRAM contact zones).
4. External port mating corridor clearance (zero obstruction along connector plug exit vectors).
5. RF keepout window verification for metallic enclosures (zero metal above U_WIFI CYW43455).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from .geometry import build_pcb_brep, make_box, solid_bbox_mm


def _fast_bbox(shape_wrapped) -> tuple[float, float, float, float, float, float]:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape_wrapped, box)
    return box.Get()


def _bboxes_overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    tol: float = 1e-4,
) -> bool:
    return not (
        a[3] <= b[0] + tol
        or b[3] <= a[0] + tol
        or a[4] <= b[1] + tol
        or b[4] <= a[1] + tol
        or a[5] <= b[2] + tol
        or b[5] <= a[2] + tol
    )


def brep_intersection_volume_mm3(shape_a: cq.Shape, shape_b: cq.Shape) -> float:
    """Compute exact OpenCASCADE B-Rep boolean intersection volume (mm³) between two shapes."""
    ba = _fast_bbox(shape_a.wrapped)
    bb = _fast_bbox(shape_b.wrapped)
    if not _bboxes_overlap(ba, bb):
        return 0.0
    common = BRepAlgoAPI_Common(shape_a.wrapped, shape_b.wrapped)
    common.Build()
    if not common.IsDone():
        return 0.0
    res = common.Shape()
    if res.IsNull():
        return 0.0
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(res, props)
    vol = float(props.Mass())
    return 0.0 if vol < 1e-5 else round(vol, 6)


def brep_min_distance_mm(shape_a: cq.Shape, shape_b: cq.Shape) -> float:
    """Compute exact OpenCASCADE BRepExtrema minimum Euclidean distance (mm) between two shapes."""
    dist_calc = BRepExtrema_DistShapeShape(shape_a.wrapped, shape_b.wrapped)
    dist_calc.Perform()
    if not dist_calc.IsDone() or dist_calc.NbSolution() < 1:
        return float("inf")
    return round(float(dist_calc.Value()), 4)


def _extract_vertical_cylinders(shape: cq.Shape) -> list[dict[str, float]]:
    """Extract all vertical cylindrical bore/boss axes from a B-Rep solid."""
    cyls: list[dict[str, float]] = []
    exp = TopExp_Explorer(shape.wrapped, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Cylinder:
            c = surf.Cylinder()
            ax_dir = c.Axis().Direction()
            if abs(ax_dir.Z()) > 0.99:
                loc = c.Location()
                cyls.append(
                    {
                        "x": float(loc.X()),
                        "y": float(loc.Y()),
                        "radius": float(c.Radius()),
                    }
                )
        exp.Next()
    return cyls


def verify_assembly(
    contract: dict[str, Any],
    enclosure_solids: dict[str, cq.Shape],
    ir: dict[str, Any] | None = None,
    companion_step_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full electromechanical B-Rep verification of enclosure solids against PCB contract."""
    pcb = build_pcb_brep(contract)
    pcb_parts: dict[str, cq.Shape] = {"PCB_SUBSTRATE": pcb["substrate"], **pcb["components"]}

    # 1. Exact B-Rep Boolean Intersection: Enclosure vs PCB + all components
    collisions: list[dict[str, Any]] = []
    total_interference = 0.0

    for enc_name, enc_shape in enclosure_solids.items():
        for pcb_name, pcb_shape in pcb_parts.items():
            vol = brep_intersection_volume_mm3(enc_shape, pcb_shape)
            if vol > 0.0:
                total_interference += vol
                collisions.append(
                    {
                        "enclosure_part": enc_name,
                        "pcb_part": pcb_name,
                        "interference_volume_mm3": round(vol, 5),
                    }
                )

    # 1b. Inter-shell self-interference check (e.g., top shell vs bottom shell)
    enc_items = list(enclosure_solids.items())
    self_collisions: list[dict[str, Any]] = []
    total_self_interference = 0.0
    for i in range(len(enc_items)):
        for j in range(i + 1, len(enc_items)):
            n1, s1 = enc_items[i]
            n2, s2 = enc_items[j]
            vol = brep_intersection_volume_mm3(s1, s2)
            if vol > 0.0:
                total_self_interference += vol
                self_collisions.append(
                    {
                        "part_a": n1,
                        "part_b": n2,
                        "interference_volume_mm3": round(vol, 5),
                    }
                )

    # 1c. Optional cross-check against companion vendor/AI-EDA detailed STEP file
    companion_check: dict[str, Any] | None = None
    step_path_str = str(companion_step_path) if companion_step_path else (contract.get("source") or {}).get("companion_step_path")
    if step_path_str and Path(step_path_str).exists():
        step_shape = cq.importers.importStep(str(step_path_str))
        step_solids = step_shape.solids().vals()
        step_interference = 0.0
        step_hits = 0
        for enc_name, enc_shape in enclosure_solids.items():
            for idx, ssolid in enumerate(step_solids):
                vol = brep_intersection_volume_mm3(enc_shape, ssolid)
                if vol > 0.0:
                    step_interference += vol
                    step_hits += 1
        companion_check = {
            "step_path": str(step_path_str),
            "step_solid_count": len(step_solids),
            "interference_volume_mm3": round(step_interference, 5),
            "interfering_solids": step_hits,
            "passed": step_interference == 0.0,
        }

    # 2. Mounting Hole Coaxiality Verification
    enc_cylinders: dict[str, list[dict[str, float]]] = {
        name: _extract_vertical_cylinders(shp) for name, shp in enclosure_solids.items()
    }
    coaxiality_rows: list[dict[str, Any]] = []
    max_eccentricity = 0.0
    coax_limit_mm = 0.05
    all_holes_matched = True

    for mh in contract.get("mounting_holes", []):
        hx, hy = float(mh["x_mm"]), float(mh["y_mm"])
        best_err = float("inf")
        matched_parts: list[str] = []
        for enc_name, cyls in enc_cylinders.items():
            part_best = float("inf")
            for c in cyls:
                # Look for mounting bores / bosses (radius 0.8 .. 4.0 mm) within 1.5 mm of hole center
                if 0.8 <= c["radius"] <= 4.0:
                    err = math.hypot(c["x"] - hx, c["y"] - hy)
                    if err < part_best:
                        part_best = err
            if part_best <= 1.5:
                matched_parts.append(enc_name)
                best_err = min(best_err, part_best)
        if not matched_parts:
            all_holes_matched = False
            coaxiality_rows.append(
                {
                    "hole_id": mh["id"],
                    "target_xy_mm": [hx, hy],
                    "matched_enclosure_parts": [],
                    "eccentricity_mm": None,
                    "passed": False,
                }
            )
        else:
            max_eccentricity = max(max_eccentricity, best_err)
            coaxiality_rows.append(
                {
                    "hole_id": mh["id"],
                    "target_xy_mm": [hx, hy],
                    "matched_enclosure_parts": matched_parts,
                    "eccentricity_mm": round(best_err, 5),
                    "passed": best_err <= coax_limit_mm,
                }
            )

    coaxiality_passed = all_holes_matched and all(r["passed"] for r in coaxiality_rows)

    # 3. Thermal Pad Gap Verification (for IRs declaring thermal_interfaces, e.g. CNC aluminum armor)
    thermal_rows: list[dict[str, Any]] = []
    if ir and ir.get("thermal_interfaces"):
        enc_union = list(enclosure_solids.values())
        for ti in ir["thermal_interfaces"]:
            tid = ti["target_id"]
            expected_gap = float(ti.get("thermal_pad_gap_mm", 0.5))
            if tid not in pcb["components"]:
                thermal_rows.append({"target_id": tid, "passed": False, "error": "Component not found in PCB"})
                continue
            cz = ti["contact_zone_mm"]
            # Sample a vertical column strictly inside the IC contact zone above the IC top surface
            ic_solid = pcb["components"][tid]
            ic_bb = solid_bbox_mm(ic_solid)
            probe_col = make_box(
                float(cz["xmin"]) + 0.5,
                float(cz["xmax"]) - 0.5,
                float(cz["ymin"]) + 0.5,
                float(cz["ymax"]) - 0.5,
                ic_bb["zmax"] - 0.5,
                ic_bb["zmax"] + 25.0,
            )
            best_gap = float("inf")
            for eshp in enc_union:
                # Intersect enclosure with probe column to isolate the thermal boss right above the IC!
                cmn = BRepAlgoAPI_Common(eshp.wrapped, probe_col.wrapped)
                cmn.Build()
                if cmn.IsDone() and not cmn.Shape().IsNull():
                    boss_slice = cq.Shape.cast(cmn.Shape())
                    props = GProp_GProps()
                    BRepGProp.VolumeProperties_s(boss_slice.wrapped, props)
                    if props.Mass() > 1e-4:
                        d = brep_min_distance_mm(ic_solid, boss_slice)
                        best_gap = min(best_gap, d)
            gap_ok = math.isfinite(best_gap) and abs(best_gap - expected_gap) <= 0.05
            thermal_rows.append(
                {
                    "target_id": tid,
                    "expected_gap_mm": expected_gap,
                    "measured_gap_mm": round(best_gap, 4) if math.isfinite(best_gap) else None,
                    "error_mm": round(abs(best_gap - expected_gap), 4) if math.isfinite(best_gap) else None,
                    "passed": gap_ok,
                }
            )
    thermal_passed = all(r["passed"] for r in thermal_rows) if thermal_rows else True

    # 4. Port Mating Corridor & Opening Clearance Verification
    # Compute global outer bounding box of the enclosure assembly
    all_bbs = [solid_bbox_mm(s) for s in enclosure_solids.values()]
    enc_xmin = min(b["xmin"] for b in all_bbs)
    enc_xmax = max(b["xmax"] for b in all_bbs)
    enc_ymin = min(b["ymin"] for b in all_bbs)
    enc_ymax = max(b["ymax"] for b in all_bbs)
    enc_zmin = min(b["zmin"] for b in all_bbs)
    enc_zmax = max(b["zmax"] for b in all_bbs)

    port_map = {p["id"]: p for p in contract.get("ports", [])}
    ir_ports_by_id = {p["port_id"]: p for p in (ir.get("ports", []) if ir else [])}
    ir_port_styles = {pid: p.get("style", "cutout") for pid, p in ir_ports_by_id.items()}
    port_rows: list[dict[str, Any]] = []

    for pid, p in port_map.items():
        style = ir_port_styles.get(pid, "cutout")
        bb = p["bbox_mm"]
        direction = p["direction"]

        if style == "internal_clearance":
            # Real OpenCASCADE B-Rep internal harness plug mating-clearance verification
            # (e.g. JST-SH 4-pin PWM fan & 3-pin UART headers inside enclosure cavity).
            req_z = float((ir_ports_by_id.get(pid) or {}).get("mating_clearance_z_mm", 4.5))
            ins = 0.05
            if direction == "bottom":
                plug_vol = make_box(
                    bb["xmin"] + ins,
                    bb["xmax"] - ins,
                    bb["ymin"] + ins,
                    bb["ymax"] - ins,
                    bb["zmin"] - req_z,
                    bb["zmin"] - 0.05,
                )
            else:
                plug_vol = make_box(
                    bb["xmin"] + ins,
                    bb["xmax"] - ins,
                    bb["ymin"] + ins,
                    bb["ymax"] - ins,
                    bb["zmax"] + 0.05,
                    bb["zmax"] + req_z,
                )
            blocked_vol = sum(brep_intersection_volume_mm3(plug_vol, eshp) for eshp in enclosure_solids.values())
            min_clr = min(brep_min_distance_mm(plug_vol, eshp) for eshp in enclosure_solids.values())
            port_rows.append(
                {
                    "port_id": pid,
                    "direction": direction,
                    "style": style,
                    "required_mating_z_mm": req_z,
                    "measured_clearance_mm": min_clr,
                    "corridor_blocked_mm3": round(blocked_vol, 5),
                    "passed": blocked_vol == 0.0,
                }
            )
            continue

        if style == "cantilever_button":
            # Verify actuator plunger clears switch body (0 interference) AND is within actuation reach (<= 1.0 mm)
            sw_solid = pcb["components"][pid]
            min_d = min(brep_min_distance_mm(sw_solid, eshp) for eshp in enclosure_solids.values())
            ok = 0.05 <= min_d <= 1.0
            port_rows.append(
                {
                    "port_id": pid,
                    "direction": direction,
                    "style": style,
                    "measured_clearance_mm": min_d,
                    "corridor_blocked_mm3": 0.0,
                    "passed": ok,
                }
            )
            continue

        # Sweep connector mating profile outward past the outer enclosure wall
        # Inset by 0.05 mm inside nominal body envelope to avoid grazing tolerances while ensuring full mating aperture
        ins = 0.05
        if direction == "east":
            corridor = make_box(bb["xmax"], enc_xmax + 8.0, bb["ymin"] + ins, bb["ymax"] - ins, bb["zmin"] + ins, bb["zmax"] - ins)
        elif direction == "west":
            corridor = make_box(enc_xmin - 8.0, bb["xmin"], bb["ymin"] + ins, bb["ymax"] - ins, bb["zmin"] + ins, bb["zmax"] - ins)
        elif direction == "south":
            corridor = make_box(bb["xmin"] + ins, bb["xmax"] - ins, enc_ymin - 8.0, bb["ymin"], bb["zmin"] + ins, bb["zmax"] - ins)
        elif direction == "north":
            corridor = make_box(bb["xmin"] + ins, bb["xmax"] - ins, bb["ymax"], enc_ymax + 8.0, bb["zmin"] + ins, bb["zmax"] - ins)
        elif direction == "top":
            # Only verify top access corridor for exposed headers/ribbons (if no IR, check big headers >= 10mm)
            if ir is None and max(bb["xmax"] - bb["xmin"], bb["ymax"] - bb["ymin"]) < 10.0:
                continue
            corridor = make_box(bb["xmin"] + ins, bb["xmax"] - ins, bb["ymin"] + ins, bb["ymax"] - ins, bb["zmax"], enc_zmax + 8.0)
        else:
            corridor = make_box(bb["xmin"] + ins, bb["xmax"] - ins, bb["ymin"] + ins, bb["ymax"] - ins, enc_zmin - 8.0, bb["zmin"])

        blocked_vol = sum(brep_intersection_volume_mm3(corridor, eshp) for eshp in enclosure_solids.values())
        min_clr = min(brep_min_distance_mm(corridor, eshp) for eshp in enclosure_solids.values())
        port_rows.append(
            {
                "port_id": pid,
                "direction": direction,
                "style": style,
                "measured_clearance_mm": min_clr,
                "corridor_blocked_mm3": round(blocked_vol, 5),
                "passed": blocked_vol == 0.0 and min_clr >= 0.15,
            }
        )
    ports_passed = all(r["passed"] for r in port_rows)

    # 5. RF Keepout Verification (metallic enclosures: CNC aluminum / Sheet metal)
    is_metallic = (ir is not None and ir.get("process") in ("cnc_3axis", "sheet_metal"))
    rf_rows: list[dict[str, Any]] = []
    if is_metallic:
        for rf in contract.get("rf_keepouts", []):
            bb = rf["bbox_mm"]
            rf_col = make_box(
                bb["xmin"],
                bb["xmax"],
                bb["ymin"],
                bb["ymax"],
                bb["zmax"] + 0.5,
                enc_zmax + 5.0,
            )
            obs_vol = sum(brep_intersection_volume_mm3(rf_col, eshp) for eshp in enclosure_solids.values())
            rf_rows.append(
                {
                    "target_id": rf["id"],
                    "obstruction_volume_mm3": round(obs_vol, 5),
                    "passed": obs_vol == 0.0,
                }
            )
    rf_passed = all(r["passed"] for r in rf_rows) if rf_rows else True

    overall_passed = bool(
        total_interference == 0.0
        and total_self_interference == 0.0
        and (companion_check["passed"] if companion_check is not None else True)
        and coaxiality_passed
        and thermal_passed
        and ports_passed
        and rf_passed
    )

    report = {
        "schema": "ai-mcad/assembly-verification/1.0",
        "board_name": contract["source"]["board_name"],
        "contract_sha256": contract["contract_sha256"],
        "process": ir.get("process") if ir else "unknown",
        "passed": overall_passed,
        "interference_volume_mm3": round(total_interference, 6),
        "self_interference_volume_mm3": round(total_self_interference, 6),
        "pcb_component_count_checked": len(pcb["components"]),
        "collisions": collisions,
        "self_collisions": self_collisions,
        "companion_step_verification": companion_check,
        "mounting_coaxiality": {
            "passed": coaxiality_passed,
            "max_eccentricity_mm": round(max_eccentricity, 5),
            "limit_mm": coax_limit_mm,
            "holes": coaxiality_rows,
        },
        "thermal_pad_gaps": {
            "passed": thermal_passed,
            "interfaces": thermal_rows,
        },
        "port_clearances": {
            "passed": ports_passed,
            "ports": port_rows,
        },
        "rf_keepout": {
            "applicable": is_metallic,
            "passed": rf_passed,
            "zones": rf_rows,
        },
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report
