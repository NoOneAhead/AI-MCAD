"""Shared OpenCASCADE / CadQuery B-Rep utilities, PCB assembly builder, and CAD exporters."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cadquery as cq
import ezdxf
import numpy as np
import trimesh
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def make_box(xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float) -> cq.Solid:
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    if dx <= 1e-6 or dy <= 1e-6 or dz <= 1e-6:
        raise ValueError(f"Degenerate box dimensions: ({dx}, {dy}, {dz})")
    return cq.Solid.makeBox(dx, dy, dz, cq.Vector(xmin, ymin, zmin))


def make_rounded_box(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
    radius: float,
) -> cq.Solid:
    """Create a vertical prism with rounded vertical corners in XY."""
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    if dx <= 1e-6 or dy <= 1e-6 or dz <= 1e-6:
        raise ValueError(f"Degenerate rounded box dimensions: ({dx}, {dy}, {dz})")
    r = min(radius, dx * 0.49, dy * 0.49)
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    if r <= 1e-5:
        return make_box(xmin, xmax, ymin, ymax, zmin, zmax)
    wp = (
        cq.Workplane("XY")
        .workplane(offset=zmin)
        .center(cx, cy)
        .sketch()
        .rect(dx, dy)
        .vertices()
        .fillet(r)
        .finalize()
        .extrude(dz)
    )
    solids = wp.solids().vals()
    if len(solids) != 1:
        raise RuntimeError(f"Expected 1 solid from make_rounded_box, got {len(solids)}")
    return solids[0]


def make_cylinder(x: float, y: float, zmin: float, zmax: float, radius: float) -> cq.Solid:
    dz = zmax - zmin
    if dz <= 1e-6 or radius <= 1e-6:
        raise ValueError(f"Degenerate cylinder: r={radius}, dz={dz}")
    return cq.Solid.makeCylinder(radius, dz, cq.Vector(x, y, zmin), cq.Vector(0, 0, 1))


def make_port_profile_polygon_2d(
    profile: dict[str, Any],
    clearance_mm: float,
    z_floor_min_mm: float | None = None,
    mode: str = "exact",
) -> list[tuple[float, float]]:
    """Build a closed CCW 2D ``(s, z)`` polygon for a side-wall port opening or mating corridor.

    Parameters
    ----------
    profile:
        Contract ``opening_profile`` dict (``shape`` in ``"rect" | "trapezoid" | "stadium"``).
    clearance_mm:
        Outward clearance expansion (positive for enclosure cutouts, negative for inset corridors,
        ``0.0`` for exact metallic receptacle geometry).
    z_floor_min_mm:
        Optional minimum Z clamp for bottom edge (e.g. ``board_t + 0.02`` to conceal PCB substrate edge).
    mode:
        ``"exact"`` (smooth semicircular stadium / exact trapezoid for laser sheet-metal & B-Rep checks)
        or ``"print3d_45deg"`` (symmetric 45°-chamfered octagon stadium for zero-overhang FDM printing).
    """
    shape = str(profile.get("shape", "rect"))
    s_lo = float(profile["s_min_mm"]) - float(clearance_mm)
    s_hi = float(profile["s_max_mm"]) + float(clearance_mm)
    if clearance_mm >= 0.0:
        z_bot_drop = min(float(clearance_mm), 0.14) if z_floor_min_mm is not None else float(clearance_mm)
        z_lo = float(profile["z_min_mm"]) - z_bot_drop
        if z_floor_min_mm is not None:
            z_lo = max(float(z_floor_min_mm), z_lo)
    else:
        z_lo = float(profile["z_min_mm"]) - float(clearance_mm)
    z_hi = float(profile["z_max_mm"]) + float(clearance_mm)

    w = s_hi - s_lo
    h = z_hi - z_lo
    if w <= 1e-4 or h <= 1e-4:
        raise ValueError(f"Degenerate port profile polygon: w={w}, h={h}")

    if shape == "trapezoid":
        ch = float(profile.get("chamfer_mm", 0.85))
        if clearance_mm < 0.0:
            ch = max(0.05, ch + float(clearance_mm) * 0.4)
        ch = min(ch, w * 0.34, h * 0.48)
        return [
            (round(s_lo + ch, 4), round(z_lo, 4)),
            (round(s_hi - ch, 4), round(z_lo, 4)),
            (round(s_hi, 4), round(z_lo + ch, 4)),
            (round(s_hi, 4), round(z_hi, 4)),
            (round(s_lo, 4), round(z_hi, 4)),
            (round(s_lo, 4), round(z_lo + ch, 4)),
        ]

    if shape == "stadium":
        r_base = float(profile.get("corner_radius_mm", h * 0.42))
        if mode == "print3d_45deg":
            ch = min(r_base * 0.82, h * 0.38, w * 0.32)
            return [
                (round(s_lo + ch, 4), round(z_lo, 4)),
                (round(s_hi - ch, 4), round(z_lo, 4)),
                (round(s_hi, 4), round(z_lo + ch, 4)),
                (round(s_hi, 4), round(z_hi - ch, 4)),
                (round(s_hi - ch, 4), round(z_hi, 4)),
                (round(s_lo + ch, 4), round(z_hi, 4)),
                (round(s_lo, 4), round(z_hi - ch, 4)),
                (round(s_lo, 4), round(z_lo + ch, 4)),
            ]

        r = r_base + (float(clearance_mm) * 0.5 if clearance_mm >= 0.0 else float(clearance_mm))
        r = max(0.08, min(r, h * 0.49, w * 0.49))
        # Smooth multi-segment rounded stadium (6 segments per 90° corner -> 12 per semicircular end)
        n_seg = 6
        pts: list[tuple[float, float]] = []
        corners = (
            (s_hi - r, z_lo + r, -math.pi / 2.0, 0.0),          # bottom-right
            (s_hi - r, z_hi - r, 0.0, math.pi / 2.0),           # top-right
            (s_lo + r, z_hi - r, math.pi / 2.0, math.pi),       # top-left
            (s_lo + r, z_lo + r, math.pi, 1.5 * math.pi),       # bottom-left
        )
        for cx_c, cz_c, a0, a1 in corners:
            for k in range(n_seg + 1):
                ang = a0 + (a1 - a0) * (k / n_seg)
                pt = (round(cx_c + r * math.cos(ang), 4), round(cz_c + r * math.sin(ang), 4))
                if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) > 1e-4:
                    pts.append(pt)
        if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-4:
            pts.pop()
        return pts

    # Default "rect"
    return [
        (round(s_lo, 4), round(z_lo, 4)),
        (round(s_hi, 4), round(z_lo, 4)),
        (round(s_hi, 4), round(z_hi, 4)),
        (round(s_lo, 4), round(z_hi, 4)),
    ]


def make_port_profile_solid(
    direction: str,
    wall_lo: float,
    wall_hi: float,
    poly_sz: list[tuple[float, float]],
) -> cq.Solid:
    """Extrude a closed 2D ``(s, z)`` port profile across ``[wall_lo, wall_hi]`` along the wall normal.

    For ``south`` / ``north`` walls: ``s`` is world X, extrusion runs along world Y from ``wall_lo`` to ``wall_hi``.
    For ``west`` / ``east`` walls: ``s`` is world Y, extrusion runs along world X from ``wall_lo`` to ``wall_hi``.
    """
    depth = float(wall_hi) - float(wall_lo)
    if depth <= 1e-6 or len(poly_sz) < 3:
        raise ValueError(f"Degenerate port profile solid: depth={depth}, verts={len(poly_sz)}")

    if direction in ("south", "north"):
        # Workplane("XZ") normal points along -Y, so offset=-wall_hi places sketch at Y=wall_hi
        # and extrude(depth) sweeps from Y=wall_hi to Y=wall_lo (exact world Y in [wall_lo, wall_hi]).
        wp = (
            cq.Workplane("XZ")
            .workplane(offset=-float(wall_hi))
            .polyline([(float(s), float(z)) for (s, z) in poly_sz])
            .close()
            .extrude(depth)
        )
    elif direction in ("west", "east"):
        # Workplane("YZ") normal points along +X, so offset=wall_lo sweeps X in [wall_lo, wall_hi].
        wp = (
            cq.Workplane("YZ")
            .workplane(offset=float(wall_lo))
            .polyline([(float(s), float(z)) for (s, z) in poly_sz])
            .close()
            .extrude(depth)
        )
    else:
        raise ValueError(f"make_port_profile_solid requires side direction, got {direction!r}")

    solids = wp.solids().vals()
    if len(solids) != 1:
        raise RuntimeError(f"Expected 1 solid from make_port_profile_solid, got {len(solids)}")
    return solids[0]


def make_filleted_port_profile_solid(
    direction: str,
    wall_lo: float,
    wall_hi: float,
    profile: dict[str, Any],
    clearance_mm: float,
    z_floor_min_mm: float | None = None,
    corner_fillet_mm: float = 0.45,
) -> cq.Solid:
    """Create a CNC side-milling port cutter solid with true analytical OCCT cylindrical fillets.

    Unlike polyline approximations, this constructs true ``GeomAbs_Cylinder`` + ``GeomAbs_Plane``
    tangent faces so ``CNC-05`` verifies exact internal fillet radii (``R >= 0.40 mm``) with zero
    faceted sharp concave edges:
    - ``stadium`` (USB-C): smooth analytical rounded-stadium ends (``R >= 1.50 mm``)
    - ``trapezoid`` (Micro-HDMI / HDMI): 6-edge 45° bottom-chamfered trapezoid with all 6 lengthwise
      internal corners filleted to ``R = corner_fillet_mm`` (default ``0.45 mm``)
    - ``rect``: analytical rounded rectangle with ``R = corner_fillet_mm``
    """
    depth = float(wall_hi) - float(wall_lo)
    if depth <= 1e-6:
        raise ValueError(f"Degenerate filleted port profile depth: {depth}")

    shape = str(profile.get("shape", "rect"))
    s_lo = float(profile["s_min_mm"]) - float(clearance_mm)
    s_hi = float(profile["s_max_mm"]) + float(clearance_mm)
    z_bot_drop = min(float(clearance_mm), 0.14) if (z_floor_min_mm is not None and clearance_mm >= 0.0) else float(clearance_mm)
    z_lo = float(profile["z_min_mm"]) - z_bot_drop
    if z_floor_min_mm is not None:
        z_lo = max(float(z_floor_min_mm), z_lo)
    z_hi = float(profile["z_max_mm"]) + float(clearance_mm)
    w, h = s_hi - s_lo, z_hi - z_lo
    cs, cz = 0.5 * (s_lo + s_hi), 0.5 * (z_lo + z_hi)

    if shape == "stadium":
        r_base = float(profile.get("corner_radius_mm", h * 0.42))
        r = min(max(r_base + float(clearance_mm) * 0.5, float(corner_fillet_mm)), h * 0.49, w * 0.49)
        if direction in ("south", "north"):
            wp = (
                cq.Workplane("XZ")
                .workplane(offset=-float(wall_hi))
                .center(cs, cz)
                .sketch()
                .rect(w, h)
                .vertices()
                .fillet(r)
                .finalize()
                .extrude(depth)
            )
        elif direction in ("west", "east"):
            wp = (
                cq.Workplane("YZ")
                .workplane(offset=float(wall_lo))
                .center(cs, cz)
                .sketch()
                .rect(w, h)
                .vertices()
                .fillet(r)
                .finalize()
                .extrude(depth)
            )
        else:
            raise ValueError(f"Unsupported side direction: {direction!r}")
        return wp.solids().val()

    if shape == "trapezoid":
        poly = make_port_profile_polygon_2d(profile, clearance_mm, z_floor_min_mm=z_floor_min_mm, mode="exact")
        raw_prism = make_port_profile_solid(direction, wall_lo, wall_hi, poly)
        r = min(float(corner_fillet_mm), w * 0.18, h * 0.22)
        if r <= 1e-4:
            return raw_prism
        axis_sel = "|Y" if direction in ("south", "north") else "|X"
        filleted = cq.Workplane(obj=raw_prism).edges(axis_sel).fillet(r).solids().val()
        return filleted

    # Default "rect" with analytical corner fillets
    r = min(float(corner_fillet_mm), h * 0.45, w * 0.45)
    if r <= 1e-4:
        poly = make_port_profile_polygon_2d(profile, clearance_mm, z_floor_min_mm=z_floor_min_mm, mode="exact")
        return make_port_profile_solid(direction, wall_lo, wall_hi, poly)
    if direction in ("south", "north"):
        wp = (
            cq.Workplane("XZ")
            .workplane(offset=-float(wall_hi))
            .center(cs, cz)
            .sketch()
            .rect(w, h)
            .vertices()
            .fillet(r)
            .finalize()
            .extrude(depth)
        )
    elif direction in ("west", "east"):
        wp = (
            cq.Workplane("YZ")
            .workplane(offset=float(wall_lo))
            .center(cs, cz)
            .sketch()
            .rect(w, h)
            .vertices()
            .fillet(r)
            .finalize()
            .extrude(depth)
        )
    else:
        raise ValueError(f"Unsupported side direction: {direction!r}")
    return wp.solids().val()


def solid_volume_mm3(shape: cq.Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props)
    return float(props.Mass())


def solid_bbox_mm(shape: cq.Shape) -> dict[str, float]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, True, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return {
        "xmin": round(float(xmin), 4),
        "xmax": round(float(xmax), 4),
        "ymin": round(float(ymin), 4),
        "ymax": round(float(ymax), 4),
        "zmin": round(float(zmin), 4),
        "zmax": round(float(zmax), 4),
    }


def shape_to_trimesh(shape: cq.Shape, tolerance: float = 0.05, angular_tolerance: float = 0.15) -> trimesh.Trimesh:
    """Tessellate an OpenCASCADE Shape into a clean trimesh.Trimesh."""
    verts, tris = shape.tessellate(tolerance, angular_tolerance)
    v_arr = np.array([[v.x, v.y, v.z] for v in verts], dtype=np.float64)
    f_arr = np.array(tris, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)
    # Merge vertices within OCCT tessellation seam tolerance so watertightness is true
    mesh.merge_vertices(merge_tex=False, merge_norm=False)
    trimesh.repair.fix_normals(mesh)
    return mesh


def export_step(shape: cq.Shape | cq.Compound, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(shape, str(out), exportType="STEP")
    return out


def export_stl(shape: cq.Shape, path: str | Path, tolerance: float = 0.05) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh = shape_to_trimesh(shape, tolerance=tolerance)
    mesh.export(str(out), file_type="stl")
    return out


def export_3mf(named_shapes: dict[str, cq.Shape], path: str | Path, tolerance: float = 0.05) -> Path:
    """Export one or more named B-Rep solids into a valid multi-body 3MF package."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for name, shp in named_shapes.items():
        mesh = shape_to_trimesh(shp, tolerance=tolerance)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(str(out), file_type="3mf")
    return out


def build_pcb_brep(contract: dict[str, Any]) -> dict[str, Any]:
    """Build exact OpenCASCADE B-Rep solids for the PCB substrate (with NPTH holes) and all components."""
    board = contract["board"]
    bw = float(board["width_mm"])
    bh = float(board["height_mm"])
    bt = float(board["thickness_mm"])

    # Board substrate with actual NPTH mounting holes drilled through
    pcb_wp = cq.Workplane("XY").box(bw, bh, bt, centered=(False, False, False))
    for mh in contract.get("mounting_holes", []):
        hole_cyl = make_cylinder(mh["x_mm"], mh["y_mm"], -0.5, bt + 0.5, mh["diameter_mm"] / 2.0)
        pcb_wp = pcb_wp.cut(cq.Workplane(obj=hole_cyl))
    substrate_solid = pcb_wp.solids().val()

    port_by_id = {p["id"]: p for p in contract.get("ports", [])}
    component_solids: dict[str, cq.Solid] = {}
    for comp in contract.get("components", []):
        cid = comp["id"]
        bb = comp["bbox_mm"]
        port = port_by_id.get(cid)
        prof = (port or {}).get("opening_profile")
        pdir = (port or {}).get("direction")

        # For side connectors protruding past the board edge with a known opening_profile,
        # keep the conservative full footprint box strictly on-board (protecting solder legs/tabs)
        # while modeling the protruding metallic receptacle snout with its exact profile shape.
        if prof and pdir in ("east", "west", "south", "north"):
            snout_solid: cq.Solid | None = None
            body_solid: cq.Solid | None = None
            poly = make_port_profile_polygon_2d(prof, clearance_mm=0.0, z_floor_min_mm=None, mode="exact")
            if pdir == "south" and bb["ymin"] < -1e-4:
                snout_hi = min(0.0, bb["ymax"])
                snout_solid = make_port_profile_solid("south", bb["ymin"], snout_hi + 0.05, poly)
                if bb["ymax"] > 1e-4:
                    body_solid = make_box(bb["xmin"], bb["xmax"], 0.0, bb["ymax"], bb["zmin"], bb["zmax"])
            elif pdir == "north" and bb["ymax"] > bh + 1e-4:
                snout_lo = max(bh, bb["ymin"])
                snout_solid = make_port_profile_solid("north", snout_lo - 0.05, bb["ymax"], poly)
                if bb["ymin"] < bh - 1e-4:
                    body_solid = make_box(bb["xmin"], bb["xmax"], bb["ymin"], bh, bb["zmin"], bb["zmax"])
            elif pdir == "east" and bb["xmax"] > bw + 1e-4:
                snout_lo = max(bw, bb["xmin"])
                snout_solid = make_port_profile_solid("east", snout_lo - 0.05, bb["xmax"], poly)
                if bb["xmin"] < bw - 1e-4:
                    body_solid = make_box(bb["xmin"], bw, bb["ymin"], bb["ymax"], bb["zmin"], bb["zmax"])
            elif pdir == "west" and bb["xmin"] < -1e-4:
                snout_hi = min(0.0, bb["xmax"])
                snout_solid = make_port_profile_solid("west", bb["xmin"], snout_hi + 0.05, poly)
                if bb["xmax"] > 1e-4:
                    body_solid = make_box(0.0, bb["xmax"], bb["ymin"], bb["ymax"], bb["zmin"], bb["zmax"])

            if snout_solid is not None:
                component_solids[cid] = body_solid.fuse(snout_solid) if body_solid is not None else snout_solid
                continue

        component_solids[cid] = make_box(
            bb["xmin"], bb["xmax"], bb["ymin"], bb["ymax"], bb["zmin"], bb["zmax"]
        )

    all_solids = [substrate_solid, *component_solids.values()]
    compound = cq.Compound.makeCompound(all_solids)
    return {
        "substrate": substrate_solid,
        "components": component_solids,
        "compound": compound,
    }


def plan_led_viewport_apertures(
    contract: dict[str, Any],
    *,
    min_wall_mm: float = 1.2,
    min_slot_radius_mm: float = 0.75,
    stem_radius_mm: float = 0.60,
    radial_gap_mm: float = 0.15,
) -> list[dict[str, Any]]:
    """Plan precision top-roof optical viewport apertures for all top-mounted LED ports.

    Board- and refdes-agnostic:
    - Well-separated LEDs (center spacing >= 2 * r_bore + min_wall_mm + 0.15) receive crisp
      individual circular drilled bores of radius ``r_bore = stem_radius_mm + radial_gap_mm``
      (exact 0.15 mm radial clearance around cylindrical light-pipe stems).
    - Tightly spaced LED pairs (such as dual-status LEDs < 3.0 mm apart) merge cleanly into a
      single rounded-stadium aperture with corner radius ``max(r_bore, min_slot_radius_mm)``
      so neither thin inter-hole webs nor undersized CNC endmill corners ever occur.
    """
    top_leds = [
        p
        for p in contract.get("ports", [])
        if p.get("category") == "led" and p.get("direction") == "top" and p.get("side", "top") == "top"
    ]
    if not top_leds:
        return []

    r_bore = round(float(stem_radius_mm) + float(radial_gap_mm), 4)
    merge_dist = 2.0 * r_bore + float(min_wall_mm) + 0.15

    nodes: list[dict[str, Any]] = []
    for p in top_leds:
        bb = p["bbox_mm"]
        cx = 0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
        cy = 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
        nodes.append({"id": p["id"], "cx": cx, "cy": cy, "zmax": float(bb["zmax"]), "bb": bb})

    clusters: list[list[dict[str, Any]]] = []
    for nd in nodes:
        placed = False
        for cl in clusters:
            if any(math.hypot(nd["cx"] - o["cx"], nd["cy"] - o["cy"]) < merge_dist for o in cl):
                cl.append(nd)
                placed = True
                break
        if not placed:
            clusters.append([nd])

    apertures: list[dict[str, Any]] = []
    for cl in clusters:
        if len(cl) == 1:
            nd = cl[0]
            apertures.append(
                {
                    "kind": "circle",
                    "port_ids": [nd["id"]],
                    "leds": cl,
                    "cx": nd["cx"],
                    "cy": nd["cy"],
                    "radius_mm": r_bore,
                    "x0": nd["cx"] - r_bore,
                    "x1": nd["cx"] + r_bore,
                    "y0": nd["cy"] - r_bore,
                    "y1": nd["cy"] + r_bore,
                }
            )
        else:
            r_slot = round(max(r_bore, float(min_slot_radius_mm)), 4)
            min_cx = min(nd["cx"] for nd in cl)
            max_cx = max(nd["cx"] for nd in cl)
            min_cy = min(nd["cy"] for nd in cl)
            max_cy = max(nd["cy"] for nd in cl)
            # Ensure rounded-box width and height exceed 2 * r_slot + 0.10 mm so OCCT fillet is exact
            x0, x1 = min_cx - r_slot, max_cx + r_slot
            y0, y1 = min_cy - r_slot, max_cy + r_slot
            if (x1 - x0) < 2.0 * r_slot + 0.10:
                mid_x = 0.5 * (x0 + x1)
                x0, x1 = mid_x - (r_slot + 0.05), mid_x + (r_slot + 0.05)
            if (y1 - y0) < 2.0 * r_slot + 0.10:
                mid_y = 0.5 * (y0 + y1)
                y0, y1 = mid_y - (r_slot + 0.05), mid_y + (r_slot + 0.05)
            apertures.append(
                {
                    "kind": "stadium",
                    "port_ids": [nd["id"] for nd in cl],
                    "leds": cl,
                    "radius_mm": r_slot,
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                }
            )
    return apertures


def build_led_light_pipes(
    contract: dict[str, Any],
    roof_in_z: float,
    roof_out_z: float,
    *,
    min_wall_mm: float = 1.2,
    min_slot_radius_mm: float = 0.75,
    led_clearance_above_mm: float = 0.35,
    top_protrusion_mm: float = 0.10,
    stem_radius_mm: float = 0.60,
    radial_gap_mm: float = 0.15,
    flange_gap_below_roof_mm: float = 0.15,
) -> tuple[cq.Shape | None, list[dict[str, Any]]]:
    """Build transparent PC/PMMA optical light pipes for all top-mounted LED ports.

    Each light pipe hovers ``led_clearance_above_mm`` (default 0.35 mm) above the 0603 LED top face,
    rises cleanly through its matching roof viewport aperture with exact ``radial_gap_mm`` (0.15 mm)
    radial clearance, terminates ``top_protrusion_mm`` (+0.10 mm) flush-proud above the enclosure roof,
    and integrates an internal anti-fallout retention shoulder strictly below ``roof_in_z - 0.15 mm``.
    """
    apertures = plan_led_viewport_apertures(
        contract,
        min_wall_mm=min_wall_mm,
        min_slot_radius_mm=min_slot_radius_mm,
        stem_radius_mm=stem_radius_mm,
        radial_gap_mm=radial_gap_mm,
    )
    if not apertures:
        return None, []

    z_top = round(float(roof_out_z) + float(top_protrusion_mm), 4)
    z_flange_hi = round(float(roof_in_z) - float(flange_gap_below_roof_mm), 4)
    z_flange_lo = round(z_flange_hi - 0.90, 4)

    pipe_solids: list[cq.Solid] = []
    records: list[dict[str, Any]] = []

    for ap in apertures:
        leds = ap["leds"]
        max_led_z_bot = max(round(nd["zmax"] + float(led_clearance_above_mm), 4) for nd in leds)
        if z_top <= max_led_z_bot + 0.3:
            continue
        fl_lo = max(max_led_z_bot + 0.25, z_flange_lo)

        if ap["kind"] == "circle":
            nd = leds[0]
            z_bot = round(nd["zmax"] + float(led_clearance_above_mm), 4)
            cx, cy = nd["cx"], nd["cy"]
            cl_solid = make_cylinder(cx, cy, z_bot, z_top, stem_radius_mm)
            if z_flange_hi - fl_lo >= 0.30:
                collar = make_cylinder(cx, cy, fl_lo, z_flange_hi, ap["radius_mm"] + 0.75)
                cl_solid = cl_solid.fuse(collar)
            pipe_solids.append(cl_solid)
            records.append(
                {
                    "port_id": nd["id"],
                    "aperture_kind": "circle",
                    "center_xy_mm": [round(cx, 3), round(cy, 3)],
                    "z_mm": [z_bot, z_top],
                    "stem_diameter_mm": round(2.0 * stem_radius_mm, 3),
                    "bore_diameter_mm": round(2.0 * ap["radius_mm"], 3),
                    "radial_clearance_mm": radial_gap_mm,
                    "gap_above_led_mm": led_clearance_above_mm,
                }
            )
        else:
            # Dual/clustered optical light pipe: individual collector stems above each 0603 LED,
            # internal anti-fallout retention shoulder, and conformal top optical lens bar clearing
            # the roof stadium aperture by exact radial_gap_mm (0.15 mm) on all sides.
            cl_solid: cq.Solid | None = None
            for nd in leds:
                z_bot = round(nd["zmax"] + float(led_clearance_above_mm), 4)
                stem = make_cylinder(nd["cx"], nd["cy"], z_bot, z_flange_hi, stem_radius_mm)
                cl_solid = stem if cl_solid is None else cl_solid.fuse(stem)
                records.append(
                    {
                        "port_id": nd["id"],
                        "aperture_kind": "stadium",
                        "center_xy_mm": [round(nd["cx"], 3), round(nd["cy"], 3)],
                        "z_mm": [z_bot, z_top],
                        "stem_diameter_mm": round(2.0 * stem_radius_mm, 3),
                        "radial_clearance_mm": radial_gap_mm,
                        "gap_above_led_mm": led_clearance_above_mm,
                    }
                )
            assert cl_solid is not None
            lens_x0 = ap["x0"] + radial_gap_mm
            lens_x1 = ap["x1"] - radial_gap_mm
            lens_y0 = ap["y0"] + radial_gap_mm
            lens_y1 = ap["y1"] - radial_gap_mm
            lens_r = max(0.35, min(ap["radius_mm"] - radial_gap_mm, 0.45 * (lens_x1 - lens_x0), 0.45 * (lens_y1 - lens_y0)))
            lens_head = make_rounded_box(lens_x0, lens_x1, lens_y0, lens_y1, fl_lo, z_top, lens_r)
            cl_solid = cl_solid.fuse(lens_head)

            if z_flange_hi - fl_lo >= 0.30:
                fl_pad = 0.75
                col_x0, col_x1 = ap["x0"] - fl_pad, ap["x1"] + fl_pad
                col_y0, col_y1 = ap["y0"] - fl_pad, ap["y1"] + fl_pad
                col_r = min(ap["radius_mm"] + 0.4, 0.45 * (col_x1 - col_x0), 0.45 * (col_y1 - col_y0))
                collar = make_rounded_box(col_x0, col_x1, col_y0, col_y1, fl_lo, z_flange_hi, col_r)
                cl_solid = cl_solid.fuse(collar)
            pipe_solids.append(cl_solid)

    if not pipe_solids:
        return None, []
    result: cq.Shape = pipe_solids[0] if len(pipe_solids) == 1 else cq.Compound.makeCompound(pipe_solids)
    return result, records


def plan_flush_bezel_groups(
    contract: dict[str, Any],
    ir: dict[str, Any],
    outer_bounds: dict[str, float],
    inner_bounds: dict[str, float],
    *,
    trigger_recess_mm: float = 1.2,
    target_recess_mm: float = 0.6,
    min_wall_keep_mm: float = 1.2,
    side_margin_mm: float = 1.8,
    merge_gap_mm: float = 3.0,
    categories: tuple[str, ...] = ("shielded_io", "card_slot"),
) -> list[dict[str, Any]]:
    """Dynamically group recessed external ports needing outer flush bezel pockets or inset tabs.

    Board- and refdes-agnostic: inspects only contract port category, direction, side, and bbox.
    """
    port_map = {p["id"]: p for p in contract.get("ports", [])}
    candidates_by_dir: dict[str, list[dict[str, Any]]] = {"east": [], "west": [], "south": [], "north": []}

    for pir in ir.get("ports", []):
        pid = pir["port_id"]
        if pid not in port_map:
            continue
        style = pir.get("style", "cutout")
        if style in ("internal_clearance", "cantilever_button", "viewport"):
            continue
        p = port_map[pid]
        direction = pir["direction"]
        if direction not in candidates_by_dir or p["category"] not in categories:
            continue

        bb = p["bbox_mm"]
        prof = p.get("opening_profile")
        clr = float(pir.get("clearance_mm", 0.8))
        sign = 1.0 if direction in ("east", "north") else -1.0
        board = contract.get("board") or {}
        bw_c = float(board.get("width_mm", 0.0))
        bh_c = float(board.get("height_mm", 0.0))
        if direction == "east":
            front = float(bb["xmax"])
            board_inset = max(0.0, bw_c - front)
            s0, s1 = (
                (float(prof["s_min_mm"]) - clr, float(prof["s_max_mm"]) + clr)
                if prof
                else (float(bb["ymin"]) - clr, float(bb["ymax"]) + clr)
            )
        elif direction == "west":
            front = float(bb["xmin"])
            board_inset = max(0.0, front)
            s0, s1 = (
                (float(prof["s_min_mm"]) - clr, float(prof["s_max_mm"]) + clr)
                if prof
                else (float(bb["ymin"]) - clr, float(bb["ymax"]) + clr)
            )
        elif direction == "north":
            front = float(bb["ymax"])
            board_inset = max(0.0, bh_c - front)
            s0, s1 = (
                (float(prof["s_min_mm"]) - clr, float(prof["s_max_mm"]) + clr)
                if prof
                else (float(bb["xmin"]) - clr, float(bb["xmax"]) + clr)
            )
        else:
            front = float(bb["ymin"])
            board_inset = max(0.0, front)
            s0, s1 = (
                (float(prof["s_min_mm"]) - clr, float(prof["s_max_mm"]) + clr)
                if prof
                else (float(bb["xmin"]) - clr, float(bb["xmax"]) + clr)
            )

        recess = sign * (outer_bounds[direction] - front)
        # Only carve outer bezel pockets / inset tabs when the enclosure wall itself sits far
        # outside the board edge (not when a connector is recessed inward inside the PCB outline).
        if board_inset > 0.2:
            if (recess - board_inset) <= 2.60 + 1e-6:
                continue
        elif recess <= trigger_recess_mm + 1e-6:
            continue

        candidates_by_dir[direction].append(
            {
                "port_id": pid,
                "side_mount": p["side"],
                "front": front,
                "sign": sign,
                "s0": s0,
                "s1": s1,
                "z0": float(bb["zmin"]),
                "z1": float(bb["zmax"]),
            }
        )

    groups: list[dict[str, Any]] = []
    for direction, items in candidates_by_dir.items():
        if not items:
            continue
        items.sort(key=lambda d: (d["side_mount"], d["s0"]))
        sign = items[0]["sign"]

        # Group nearby ports on the same wall & mounting face whose bezel envelopes meet
        buckets: list[list[dict[str, Any]]] = []
        for item in items:
            placed = False
            for b in buckets:
                if b[0]["side_mount"] != item["side_mount"]:
                    continue
                b_s0 = min(x["s0"] for x in b) - side_margin_mm
                b_s1 = max(x["s1"] for x in b) + side_margin_mm
                b_z0 = min(x["z0"] for x in b)
                b_z1 = max(x["z1"] for x in b)
                s_close = not (item["s1"] + side_margin_mm + merge_gap_mm < b_s0 or item["s0"] - side_margin_mm - merge_gap_mm > b_s1)
                z_close = not (item["z1"] + 3.0 < b_z0 or item["z0"] - 3.0 > b_z1)
                if s_close and z_close:
                    b.append(item)
                    placed = True
                    break
            if not placed:
                buckets.append([item])

        for b in buckets:
            # Target the most-inward front face in the group so every port clears recess target,
            # while avoiding excessive protrusion (> 1.0 mm) on any co-grouped port.
            front_in = min(x["front"] for x in b) if sign > 0 else max(x["front"] for x in b)
            front_out = max(x["front"] for x in b) if sign > 0 else min(x["front"] for x in b)
            desired = front_in + sign * target_recess_mm
            min_safe_protrude = front_out - sign * 1.0
            if sign > 0:
                desired = max(desired, min_safe_protrude)
                min_wall_coord = inner_bounds[direction] + min_wall_keep_mm
                panel_coord = min(outer_bounds[direction], max(desired, min_wall_coord))
            else:
                desired = min(desired, min_safe_protrude)
                min_wall_coord = inner_bounds[direction] - min_wall_keep_mm
                panel_coord = max(outer_bounds[direction], min(desired, min_wall_coord))

            pocket_depth = sign * (outer_bounds[direction] - panel_coord)
            if pocket_depth < 0.15:
                continue

            raw_s0 = min(x["s0"] for x in b)
            raw_s1 = max(x["s1"] for x in b)
            groups.append(
                {
                    "direction": direction,
                    "side_mount": b[0]["side_mount"],
                    "port_ids": [x["port_id"] for x in b],
                    "port_span": [raw_s0, raw_s1],
                    "span": [raw_s0 - side_margin_mm, raw_s1 + side_margin_mm],
                    "z_span": [min(x["z0"] for x in b), max(x["z1"] for x in b)],
                    "front_coord": front_in,
                    "outer_coord": outer_bounds[direction],
                    "inner_coord": inner_bounds[direction],
                    "panel_coord": round(panel_coord, 4),
                    "pocket_depth_mm": round(pocket_depth, 4),
                    "sign": sign,
                }
            )
    return groups


def _extract_hlr_segments(
    shape: cq.Shape,
    view_dir: tuple[float, float, float],
    x_dir: tuple[float, float, float],
    sample_step: float = 0.4,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Run OpenCASCADE HLRBRep_Algo to project visible & hidden 2D curves onto a view plane."""
    hlr = HLRBRep_Algo()
    hlr.Add(shape.wrapped)
    ax2 = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*view_dir), gp_Dir(*x_dir))
    projector = HLRAlgo_Projector(ax2)
    hlr.Projector(projector)
    hlr.Update()
    hlr.Hide()

    hlr_shapes = HLRBRep_HLRToShape(hlr)

    def _compound_to_polylines(comp) -> list[list[tuple[float, float]]]:
        if comp is None or comp.IsNull():
            return []
        polylines: list[list[tuple[float, float]]] = []
        exp = TopExp_Explorer(comp, TopAbs_EDGE)
        while exp.More():
            edge = TopoDS.Edge_s(exp.Current())
            try:
                adaptor = BRepAdaptor_Curve(edge)
                u0, u1 = adaptor.FirstParameter(), adaptor.LastParameter()
                if not (math.isfinite(u0) and math.isfinite(u1)) or abs(u1 - u0) < 1e-7:
                    exp.Next()
                    continue
                ctype = adaptor.GetType()
                if ctype == GeomAbs_Line:
                    p0, p1 = adaptor.Value(u0), adaptor.Value(u1)
                    polylines.append([(p0.X(), p0.Y()), (p1.X(), p1.Y())])
                else:
                    n = 24 if ctype == GeomAbs_Circle else max(8, min(48, int(abs(u1 - u0) / sample_step) + 8))
                    pts = []
                    for i in range(n + 1):
                        u = u0 + (u1 - u0) * (i / n)
                        p = adaptor.Value(u)
                        pts.append((p.X(), p.Y()))
                    if len(pts) >= 2:
                        polylines.append(pts)
            except Exception:
                pass
            exp.Next()
        return polylines

    visible: list[list[tuple[float, float]]] = []
    hidden: list[list[tuple[float, float]]] = []
    for getter in (hlr_shapes.VCompound, hlr_shapes.OutLineVCompound):
        visible.extend(_compound_to_polylines(getter()))
    for getter in (hlr_shapes.HCompound, hlr_shapes.OutLineHCompound):
        hidden.extend(_compound_to_polylines(getter()))
    return visible, hidden


def _normalize_polylines(
    vis: list[list[tuple[float, float]]],
    hid: list[list[tuple[float, float]]],
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]], float, float]:
    all_pts = [p for pl in (vis + hid) for p in pl]
    if not all_pts:
        return [], [], 0.0, 0.0
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    def shift(pls):
        return [[(x - xmin, y - ymin) for (x, y) in pl] for pl in pls]

    return shift(vis), shift(hid), xmax - xmin, ymax - ymin


def export_orthographic_drawing(
    shape: cq.Shape,
    dxf_path: str | Path,
    svg_path: str | Path,
    title: str,
    material: str,
    callouts: list[str] | None = None,
) -> dict[str, Any]:
    """Export real OpenCASCADE HLR 3-view orthographic engineering drawing to DXF and SVG."""
    views_spec = [
        ("TOP VIEW (+Z)", (0, 0, 1), (1, 0, 0)),
        ("BOTTOM VIEW (-Z)", (0, 0, -1), (1, 0, 0)),
        ("FRONT VIEW (-Y)", (0, -1, 0), (1, 0, 0)),
        ("RIGHT VIEW (+X)", (1, 0, 0), (0, 1, 0)),
    ]
    projected = []
    for label, vdir, xdir in views_spec:
        vis, hid = _extract_hlr_segments(shape, vdir, xdir)
        vis_n, hid_n, vw, vh = _normalize_polylines(vis, hid)
        projected.append((label, vis_n, hid_n, vw, vh))

    # Arrange in 2x2 grid with clean margin
    margin = 18.0
    gap = 24.0
    col0_w = max(projected[0][3], projected[2][3])
    col1_w = max(projected[1][3], projected[3][3])
    row0_h = max(projected[0][4], projected[1][4])
    row1_h = max(projected[2][4], projected[3][4])

    sheet_w = margin * 2 + col0_w + gap + col1_w
    sheet_h = margin * 2 + row0_h + gap + row1_h + 28.0  # extra space for title block

    offsets = [
        (margin, margin + row1_h + gap + 24.0),  # Top view (upper-left)
        (margin + col0_w + gap, margin + row1_h + gap + 24.0),  # Bottom view (upper-right)
        (margin, margin + 24.0),  # Front view (lower-left)
        (margin + col0_w + gap, margin + 24.0),  # Right view (lower-right)
    ]

    # --- DXF Output ---
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # mm
    msp = doc.modelspace()
    doc.layers.add("VISIBLE", color=7)
    doc.layers.add("HIDDEN", color=8, linetype="DASHED")
    doc.layers.add("DIMENSIONS", color=3)
    doc.layers.add("TITLEBLOCK", color=5)

    # Border & title block
    msp.add_lwpolyline(
        [(0, 0), (sheet_w, 0), (sheet_w, sheet_h), (0, sheet_h), (0, 0)],
        dxfattribs={"layer": "TITLEBLOCK"},
    )
    msp.add_line((0, 20.0), (sheet_w, 20.0), dxfattribs={"layer": "TITLEBLOCK"})
    msp.add_text(
        f"{title}  |  MAT: {material}  |  UNITS: mm  |  TOL: ±0.05",
        height=3.2,
        dxfattribs={"layer": "TITLEBLOCK", "insert": (6.0, 13.0)},
    )
    note_line = "  |  ".join(callouts or [])
    if note_line:
        msp.add_text(
            note_line[:180],
            height=2.2,
            dxfattribs={"layer": "DIMENSIONS", "insert": (6.0, 5.0)},
        )

    bb = solid_bbox_mm(shape)
    overall_dx = bb["xmax"] - bb["xmin"]
    overall_dy = bb["ymax"] - bb["ymin"]
    overall_dz = bb["zmax"] - bb["zmin"]

    svg_lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {sheet_w:.2f} {sheet_h:.2f}" '
        f'width="{sheet_w * 3:.0f}" height="{sheet_h * 3:.0f}" style="background:#0f172a">',
        '<style>'
        '.vis{fill:none;stroke:#e2e8f0;stroke-width:0.35;stroke-linecap:round}'
        '.hid{fill:none;stroke:#64748b;stroke-width:0.2;stroke-dasharray:1.2,0.8}'
        '.dim{fill:#38bdf8;font-family:monospace;font-size:3px}'
        '.hdr{fill:#f8fafc;font-family:sans-serif;font-size:3.5px;font-weight:bold}'
        '.box{fill:none;stroke:#334155;stroke-width:0.4}'
        '</style>',
        f'<rect class="box" x="1" y="1" width="{sheet_w - 2:.2f}" height="{sheet_h - 2:.2f}"/>',
        f'<line class="box" x1="1" y1="{sheet_h - 20:.2f}" x2="{sheet_w - 1:.2f}" y2="{sheet_h - 20:.2f}"/>',
        f'<text class="hdr" x="6" y="{sheet_h - 12:.2f}">{title} | {material} | {overall_dx:.2f} x {overall_dy:.2f} x {overall_dz:.2f} mm</text>',
    ]
    if note_line:
        svg_lines.append(
            f'<text class="dim" x="6" y="{sheet_h - 5:.2f}">{note_line[:160]}</text>'
        )

    total_vis_edges = 0
    total_hid_edges = 0
    for (label, vis_n, hid_n, vw, vh), (ox, oy) in zip(projected, offsets):
        total_vis_edges += len(vis_n)
        total_hid_edges += len(hid_n)
        # View label & overall dimension callout
        msp.add_text(
            f"{label} ({vw:.2f} x {vh:.2f} mm)",
            height=2.6,
            dxfattribs={"layer": "DIMENSIONS", "insert": (ox, oy - 5.5)},
        )
        svg_lines.append(
            f'<text class="dim" x="{ox:.2f}" y="{sheet_h - (oy - 4.5):.2f}">{label} ({vw:.2f} x {vh:.2f} mm)</text>'
        )
        for pl in hid_n:
            pts = [(ox + x, oy + y) for (x, y) in pl]
            if len(pts) == 2:
                msp.add_line(pts[0], pts[1], dxfattribs={"layer": "HIDDEN"})
            else:
                msp.add_lwpolyline(pts, dxfattribs={"layer": "HIDDEN"})
            spts = " ".join(f"{x:.2f},{sheet_h - y:.2f}" for (x, y) in pts)
            svg_lines.append(f'<polyline class="hid" points="{spts}"/>')
        for pl in vis_n:
            pts = [(ox + x, oy + y) for (x, y) in pl]
            if len(pts) == 2:
                msp.add_line(pts[0], pts[1], dxfattribs={"layer": "VISIBLE"})
            else:
                msp.add_lwpolyline(pts, dxfattribs={"layer": "VISIBLE"})
            spts = " ".join(f"{x:.2f},{sheet_h - y:.2f}" for (x, y) in pts)
            svg_lines.append(f'<polyline class="vis" points="{spts}"/>')

    svg_lines.append("</svg>")

    dxf_out = Path(dxf_path)
    dxf_out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(dxf_out))

    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(svg_lines), encoding="utf-8")

    return {
        "dxf_path": str(dxf_out),
        "svg_path": str(svg_out),
        "sheet_mm": [round(sheet_w, 2), round(sheet_h, 2)],
        "visible_curves": total_vis_edges,
        "hidden_curves": total_hid_edges,
        "overall_bbox_mm": [round(overall_dx, 3), round(overall_dy, 3), round(overall_dz, 3)],
    }
