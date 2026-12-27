"""Self-contained WebGL PBR Electromechanical Assembly Viewer Generator.

Produces a zero-dependency interactive HTML viewer featuring:
- True GPU WebGL Cook-Torrance GGX PBR lighting + ACES Filmic tone mapping
- Instant switching across 3D Print, CNC 6061-T6 Thermal Armor, and 5052 Sheet Metal assemblies
- Real 75-component PCB B-Rep geometry with realistic per-part PBR materials
- Enclosure transparency (X-ray透视) slider & preset
- Smooth exploded assembly slider
- Independent X / Y / Z hardware clipping planes with CAD cross-section back-face highlighting
- Live DFM & OpenCASCADE B-Rep interference/coaxiality/thermal-gap/RF-window telemetry HUD
"""

from __future__ import annotations

import base64
import json
import re
import struct
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np

from .geometry import build_pcb_brep, shape_to_trimesh


def _encode_mesh_arrays(shape: cq.Shape, tolerance: float = 0.08) -> dict[str, Any]:
    """Tessellate a B-Rep shape into flat vertex positions + face normals packed as base64 float32."""
    mesh = shape_to_trimesh(shape, tolerance=tolerance, angular_tolerance=0.2)
    # Use flat-shaded per-triangle vertices so crisp CAD edges, bevels, and fins look razor-sharp
    tris = mesh.triangles.astype(np.float32)  # (F, 3, 3)
    fnorms = np.repeat(mesh.face_normals.astype(np.float32)[:, None, :], 3, axis=1)  # (F, 3, 3)
    pos_bytes = np.ascontiguousarray(tris.reshape(-1)).tobytes()
    nrm_bytes = np.ascontiguousarray(fnorms.reshape(-1)).tobytes()
    return {
        "vertex_count": int(len(mesh.faces) * 3),
        "positions_b64": base64.b64encode(pos_bytes).decode("ascii"),
        "normals_b64": base64.b64encode(nrm_bytes).decode("ascii"),
    }


def _pcb_part_material(comp: dict[str, Any]) -> tuple[list[float], float, float, str]:
    """Return (rgb_0_1, metalness, roughness, group_label) for a PCB component."""
    pid = comp["id"].upper()
    kind = comp.get("package_kind", "").upper()
    if "SOC" in pid or "IHS" in kind:
        return [0.76, 0.79, 0.82], 0.88, 0.26, "SoC IHS"
    if "WIFI" in pid or "RF_SHIELD" in kind:
        return [0.80, 0.83, 0.86], 0.90, 0.24, "RF Shield Can"
    if "ETH" in pid or "USB" in pid or "HDMI" in pid or "MICROSD" in kind or pid == "J_SD":
        return [0.78, 0.81, 0.85], 0.92, 0.20, "Shielded I/O"
    if "GPIO" in pid:
        return [0.16, 0.17, 0.19], 0.15, 0.50, "GPIO Header"
    if "CSI" in pid or "DSI" in pid or "PCIE" in pid or "FAN" in pid or "UART" in pid:
        return [0.90, 0.87, 0.80], 0.05, 0.45, "FPC/JST Connector"
    if "SW_" in pid or "TACT" in kind:
        return [0.85, 0.72, 0.22], 0.70, 0.30, "Power Switch"
    if "D_PWR" in pid:
        return [0.95, 0.22, 0.18], 0.05, 0.25, "Power LED"
    if "D_ACT" in pid:
        return [0.18, 0.90, 0.35], 0.05, 0.25, "Activity LED"
    if pid.startswith("U_"):
        return [0.14, 0.16, 0.19], 0.08, 0.52, "IC Package"
    if pid.startswith("L_"):
        return [0.24, 0.25, 0.28], 0.20, 0.55, "Inductor"
    if pid.startswith("Y_"):
        return [0.78, 0.74, 0.58], 0.85, 0.28, "Oscillator"
    if pid.startswith("C_"):
        return [0.68, 0.50, 0.30], 0.15, 0.42, "MLCC Capacitor"
    return [0.18, 0.20, 0.24], 0.10, 0.50, "SMD Passive"


def _enclosure_part_style(process: str, part_name: str) -> dict[str, Any]:
    """Return PBR material properties, hardware flag & layered explode vector for an assembly part."""
    name_l = part_name.lower()
    if "fastener" in name_l or "screw" in name_l:
        is_bot = "bottom" in name_l or "lower" in name_l
        return {
            "color": [0.796, 0.835, 0.882],  # Brushed SS304 stainless steel (#cbd5e1)
            "emissive": [0.0, 0.0, 0.0],
            "metalness": 0.92,
            "roughness": 0.22,
            "alpha": 1.0,
            "is_optical": False,
            "is_hardware": True,
            "explode_z": -32.0 if is_bot else 40.0,
            "is_shell": True,
            "label": "SS304 Bottom Machine Screws" if is_bot else "SS304 Top Machine Screws",
        }
    if "insert" in name_l:
        return {
            "color": [0.831, 0.627, 0.090],  # Warm knurled brass (#d4a017)
            "emissive": [0.0, 0.0, 0.0],
            "metalness": 0.90,
            "roughness": 0.26,
            "alpha": 1.0,
            "is_optical": False,
            "is_hardware": True,
            "explode_z": -10.0,
            "is_shell": True,
            "label": "Knurled Brass Heat-Set Inserts",
        }
    if "thermal_pad" in name_l:
        return {
            "color": [0.220, 0.741, 0.973],  # Translucent sky-blue thermal silicone (#38bdf8)
            "emissive": [0.03, 0.08, 0.12],
            "metalness": 0.02,
            "roughness": 0.36,
            "alpha": 0.72,
            "is_optical": True,
            "is_hardware": True,
            "explode_z": 11.0,
            "is_shell": True,
            "label": "3.0 W/m·K Silicone Thermal Pads",
        }
    if "rubber_foot" in name_l or "rubber_feet" in name_l:
        return {
            "color": [0.118, 0.161, 0.231],  # Matte charcoal anti-slip silicone (#1e293b)
            "emissive": [0.0, 0.0, 0.0],
            "metalness": 0.04,
            "roughness": 0.88,
            "alpha": 1.0,
            "is_optical": False,
            "is_hardware": True,
            "explode_z": -38.0,
            "is_shell": True,
            "label": "Anti-Slip Silicone Rubber Feet",
        }
    if "light_pipe" in name_l:
        return {
            "color": [0.84, 0.95, 1.00],
            "emissive": [0.10, 0.17, 0.22],
            "metalness": 0.04,
            "roughness": 0.08,
            "alpha": 0.48,
            "is_optical": True,
            "is_hardware": True,
            "explode_z": 16.0,
            "is_shell": True,
            "label": "PC/PMMA Optical LED Light Pipes",
        }
    if "standoff" in name_l:
        is_up = "upper" in name_l or "top" in name_l
        return {
            "color": [0.831, 0.627, 0.090],  # Warm brass / PEM standoff (#d4a017)
            "emissive": [0.0, 0.0, 0.0],
            "metalness": 0.90,
            "roughness": 0.24,
            "alpha": 1.0,
            "is_optical": False,
            "is_hardware": True,
            "explode_z": 14.0 if is_up else -10.0,
            "is_shell": True,
            "label": "Upper Brass/PEM Standoffs" if is_up else "Lower Brass/PEM Standoffs",
        }
    is_top = "top" in name_l or "cover" in name_l or "armor" in name_l
    if process.endswith("3d_print"):
        return {
            "color": [0.22, 0.27, 0.34] if is_top else [0.15, 0.20, 0.26],
            "emissive": [0.0, 0.0, 0.0],
            "metalness": 0.06,
            "roughness": 0.58,
            "alpha": 1.0,
            "is_optical": False,
            "is_hardware": False,
            "explode_z": 24.0 if is_top else -18.0,
            "is_shell": True,
            "label": "3D Print Top Shell (PETG-CF)" if is_top else "3D Print Bottom Shell (PETG-CF)",
        }
    if process == "cnc_3axis":
        return {
            "color": [0.46, 0.50, 0.56] if is_top else [0.68, 0.72, 0.77],
            "emissive": [0.0, 0.0, 0.0],
            "metalness": 0.88,
            "roughness": 0.26 if is_top else 0.22,
            "alpha": 1.0,
            "is_optical": False,
            "is_hardware": False,
            "explode_z": 26.0 if is_top else -18.0,
            "is_shell": True,
            "label": "CNC 6061-T6 Thermal Armor (Top)" if is_top else "CNC 6061-T6 Baseplate (Bottom)",
        }
    # sheet_metal
    return {
        "color": [0.34, 0.40, 0.48] if is_top else [0.76, 0.79, 0.83],
        "emissive": [0.0, 0.0, 0.0],
        "metalness": 0.84,
        "roughness": 0.30 if is_top else 0.24,
        "alpha": 1.0,
        "is_optical": False,
        "is_hardware": False,
        "explode_z": 26.0 if is_top else -20.0,
        "is_shell": True,
        "label": "5052 Al Folded Top Cover (1.0 mm)" if is_top else "5052 Al Folded Base Tray (1.0 mm)",
    }


def _read_glb_accessor(gltf: dict[str, Any], bin_blob: bytes, acc_idx: int) -> np.ndarray:
    """Decode a glTF 2.0 binary accessor into a contiguous numpy array."""
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    byte_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    comp_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    ncomp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype = np.dtype(comp_map[acc["componentType"]])
    ncomp = ncomp_map[acc["type"]]
    stride = int(bv.get("byteStride", 0))
    elem_bytes = dtype.itemsize * ncomp

    if stride == 0 or stride == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=dtype, count=count * ncomp, offset=byte_offset)
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr.copy()

    # Interleaved bufferView
    out = np.empty((count, ncomp), dtype=dtype)
    for i in range(count):
        off = byte_offset + i * stride
        out[i] = np.frombuffer(bin_blob, dtype=dtype, count=ncomp, offset=off)
    return out if ncomp > 1 else out.reshape((count,))


def _pack_pcb_from_glb(glb_path: Path, board_w: float, board_h: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load AI-EDA's native high-detail GLB model directly with all PBR materials & copper traces intact.

    AI-EDA exports glTF 2.0 in Y-up meters centered at (W/2, H/2):
        X_mm = X_glb * 1000 + board_w / 2
        Y_mm = board_h / 2 - Z_glb * 1000
        Z_mm = Y_glb * 1000
    """
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Unsupported GLB header in {glb_path}")

    pos = 12
    gltf: dict[str, Any] | None = None
    bin_blob = b""
    while pos + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
        chunk_data = raw[pos + 8 : pos + 8 + chunk_len]
        if chunk_type == 0x4E4F534A:  # JSON
            gltf = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_blob = chunk_data
        pos += 8 + chunk_len

    if gltf is None:
        raise ValueError(f"Missing JSON chunk in {glb_path}")

    materials = gltf.get("materials") or []
    # Batch geometry by material index so all 17 authentic AI-EDA PBR materials draw cleanly
    mat_buckets: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    total_tris = 0

    for mesh_def in gltf.get("meshes", []):
        mname = str(mesh_def.get("name", ""))
        is_bottom_copper = "copper_bottom" in mname.lower()
        for prim in mesh_def.get("primitives", []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            p_raw = _read_glb_accessor(gltf, bin_blob, attrs["POSITION"]).astype(np.float32)
            # Convert glTF Y-up meters (centered) -> AI-MCAD Z-up mm
            p_mm = np.empty_like(p_raw)
            p_mm[:, 0] = p_raw[:, 0] * 1000.0 + board_w * 0.5
            p_mm[:, 1] = board_h * 0.5 - p_raw[:, 2] * 1000.0
            p_mm[:, 2] = p_raw[:, 1] * 1000.0
            if is_bottom_copper:
                # Offset bottom copper traces by -0.025 mm so they never Z-fight against Z=0 soldermask
                p_mm[:, 2] -= 0.025

            if "NORMAL" in attrs:
                n_raw = _read_glb_accessor(gltf, bin_blob, attrs["NORMAL"]).astype(np.float32)
                n_mm = np.empty_like(n_raw)
                n_mm[:, 0] = n_raw[:, 0]
                n_mm[:, 1] = -n_raw[:, 2]
                n_mm[:, 2] = n_raw[:, 1]
            else:
                n_mm = None

            if "indices" in prim:
                idx = _read_glb_accessor(gltf, bin_blob, prim["indices"]).astype(np.int64)
                p_flat = p_mm[idx]
                if n_mm is not None:
                    n_flat = n_mm[idx]
                else:
                    tris = p_flat.reshape(-1, 3, 3)
                    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
                    norms = np.linalg.norm(fn, axis=1, keepdims=True)
                    fn = fn / np.maximum(norms, 1e-8)
                    n_flat = np.repeat(fn[:, None, :], 3, axis=1).reshape(-1, 3)
            else:
                p_flat = p_mm
                if n_mm is not None:
                    n_flat = n_mm
                else:
                    tris = p_flat.reshape(-1, 3, 3)
                    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
                    norms = np.linalg.norm(fn, axis=1, keepdims=True)
                    fn = fn / np.maximum(norms, 1e-8)
                    n_flat = np.repeat(fn[:, None, :], 3, axis=1).reshape(-1, 3)

            total_tris += len(p_flat) // 3
            mat_idx = int(prim.get("material", -1))
            if mat_idx not in mat_buckets:
                mat_buckets[mat_idx] = ([], [])
            mat_buckets[mat_idx][0].append(p_flat.astype(np.float32))
            mat_buckets[mat_idx][1].append(n_flat.astype(np.float32))

    items: list[dict[str, Any]] = []
    for mat_idx, (p_list, n_list) in sorted(mat_buckets.items()):
        p_all = np.ascontiguousarray(np.vstack(p_list), dtype=np.float32)
        n_all = np.ascontiguousarray(np.vstack(n_list), dtype=np.float32)
        mat_def = materials[mat_idx] if 0 <= mat_idx < len(materials) else {}
        pbr = mat_def.get("pbrMetallicRoughness") or {}
        base_col = pbr.get("baseColorFactor") or [0.65, 0.68, 0.72, 1.0]
        metal = float(pbr.get("metallicFactor", 0.2))
        rough = float(pbr.get("roughnessFactor", 0.5))
        emissive = mat_def.get("emissiveFactor") or [0.0, 0.0, 0.0]
        mname = str(mat_def.get("name", f"Material_{mat_idx}"))

        items.append(
            {
                "id": f"AIEDA_GLB_{mname}",
                "label": f"AI-EDA {mname}",
                "color": [float(base_col[0]), float(base_col[1]), float(base_col[2])],
                "metalness": metal,
                "roughness": rough,
                "emissive": [float(emissive[0]), float(emissive[1]), float(emissive[2])],
                "explode_z": 0.0,
                "is_shell": False,
                "vertex_count": int(len(p_all)),
                "positions_b64": base64.b64encode(p_all.tobytes()).decode("ascii"),
                "normals_b64": base64.b64encode(n_all.tobytes()).decode("ascii"),
            }
        )

    meta = {
        "source": "ai-eda-native-glb",
        "glb_file": glb_path.name,
        "triangles": total_tris,
        "materials": len(items),
    }
    return items, meta


def _pack_pcb_meshes(contract: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prefer AI-EDA's native high-detail GLB PCB model when available; fallback to B-Rep envelopes."""
    glb_str = (contract.get("source") or {}).get("companion_glb_path")
    if glb_str:
        glb_path = Path(glb_str)
        if glb_path.exists():
            board = contract["board"]
            return _pack_pcb_from_glb(glb_path, float(board["width_mm"]), float(board["height_mm"]))

    pcb = build_pcb_brep(contract)
    items: list[dict[str, Any]] = []

    # PCB FR-4 Substrate (with actual drilled NPTH mounting holes)
    sub_enc = _encode_mesh_arrays(pcb["substrate"], tolerance=0.06)
    items.append(
        {
            "id": "PCB_SUBSTRATE",
            "label": f"PCB Substrate ({contract['board']['width_mm']}×{contract['board']['height_mm']}×{contract['board']['thickness_mm']} mm)",
            "color": [0.08, 0.42, 0.22],
            "metalness": 0.08,
            "roughness": 0.44,
            "emissive": [0.0, 0.0, 0.0],
            "explode_z": 0.0,
            "is_shell": False,
            **sub_enc,
        }
    )

    # Group small passives by visual material for blazing fast draw calls, keep hero parts individual
    hero_ids = {
        "U_SOC",
        "U_DRAM",
        "U_WIFI",
        "J_ETH",
        "J_USB3",
        "J_USB2",
        "J_USBC",
        "J_HDMI0",
        "J_HDMI1",
        "J_GPIO40",
        "J_PCIE",
        "J_SD",
        "J_CSI0",
        "J_DSI1",
        "SW_PWR",
        "D_PWR",
        "D_ACT",
    }
    grouped_shapes: dict[str, tuple[list[cq.Solid], list[float], float, float]] = {}

    for comp in contract.get("components", []):
        cid = comp["id"]
        solid = pcb["components"][cid]
        col, met, rgh, glabel = _pcb_part_material(comp)
        if cid in hero_ids:
            enc = _encode_mesh_arrays(solid, tolerance=0.08)
            items.append(
                {
                    "id": cid,
                    "label": f"{cid} ({comp.get('mpn', '')})",
                    "color": col,
                    "metalness": met,
                    "roughness": rgh,
                    "emissive": [0.0, 0.0, 0.0],
                    "explode_z": 0.0,
                    "is_shell": False,
                    **enc,
                }
            )
        else:
            if glabel not in grouped_shapes:
                grouped_shapes[glabel] = ([], col, met, rgh)
            grouped_shapes[glabel][0].append(solid)

    for glabel, (sols, col, met, rgh) in grouped_shapes.items():
        comp_shape = cq.Compound.makeCompound(sols)
        enc = _encode_mesh_arrays(comp_shape, tolerance=0.10)
        items.append(
            {
                "id": f"PCB_GROUP_{glabel.replace(' ', '_')}",
                "label": f"PCB {glabel} ({len(sols)} parts)",
                "color": col,
                "metalness": met,
                "roughness": rgh,
                "emissive": [0.0, 0.0, 0.0],
                "explode_z": 0.0,
                "is_shell": False,
                **enc,
            }
        )
    total_tris = sum(m["vertex_count"] // 3 for m in items)
    return items, {"source": "design-json-envelopes", "triangles": total_tris, "materials": len(items)}


_DIRECTION_NORMALS: dict[str, list[float]] = {
    "east": [1.0, 0.0, 0.0],
    "west": [-1.0, 0.0, 0.0],
    "north": [0.0, 1.0, 0.0],
    "south": [0.0, -1.0, 0.0],
    "top": [0.0, 0.0, 1.0],
    "bottom": [0.0, 0.0, -1.0],
}


def format_port_label(port: dict[str, Any]) -> tuple[str, str]:
    """Derive a concise, human-readable 3D callout label and color tone from contract port metadata.

    Board- and refdes-agnostic: inspects only ``id``, ``category``, ``package_kind``, ``mpn``,
    ``direction``, and ``actuation_direction``.
    """
    pid = str(port.get("id") or "PORT").strip()
    cat = str(port.get("category") or "port").strip()
    kind = str(port.get("package_kind") or "").strip()
    mpn = str(port.get("mpn") or "").strip()
    direction = str(port.get("direction") or "").strip().lower()
    act_dir = str(port.get("actuation_direction") or direction or "").strip().lower()

    pid_u = pid.upper()
    combined = f"{pid} {kind} {mpn}".upper()
    tokens = set(re.split(r"[^A-Z0-9]+", combined))
    pid_tokens = set(re.split(r"[^A-Z0-9]+", pid_u))

    if cat == "button":
        dir_hint = f" ({act_dir})" if act_dir else ""
        return f"{pid} · BTN{dir_hint}", "control"

    if cat == "led":
        return f"{pid} · LED", "control"

    if (
        "MICRO_HDMI" in combined
        or "MICROHDMI" in combined
        or "HDMI-D" in combined
        or "HDMI_D" in combined
        or ("HDMI" in combined and ("MICRO" in tokens or "TYPED" in tokens))
    ):
        return f"{pid} · Micro-HDMI", "display"

    if "HDMI" in combined:
        return f"{pid} · HDMI", "display"

    if (
        "USBC" in combined
        or "USB_C" in combined
        or "USB-C" in combined
        or "TYPE_C" in combined
        or "TYPEC" in combined
        or "USB4110" in combined
        or "USB4105" in combined
    ):
        return f"{pid} · USB-C", "power"

    if "USB3" in combined or "USB_3" in combined or "USB-3" in combined:
        return f"{pid} · USB 3.0", "io"

    if "USB2" in combined or "USB_2" in combined or "USB-2" in combined:
        return f"{pid} · USB 2.0", "io"

    if "USB" in combined:
        return f"{pid} · USB", "io"

    if (
        "RJ45" in combined
        or "ETH" in tokens
        or "GBE" in tokens
        or "ETHERNET" in combined
        or "MAGJACK" in combined
    ):
        return f"{pid} · RJ45 GbE", "io"

    if (
        cat == "card_slot"
        or "MICROSD" in combined
        or "MICRO_SD" in combined
        or "SDCARD" in combined
        or "SD_CARD" in combined
        or "SD" in tokens
    ):
        return f"{pid} · microSD", "storage"

    if "PCIE" in combined:
        return f"{pid} · PCIe FPC", "bus"

    # Check DSI before CSI so shared MIPI FPC footprints (e.g. MIPI_CSI_FPC_ZIF on a DSI port) label accurately
    if "DSI" in pid_u or "DSI" in tokens:
        return f"{pid} · MIPI-DSI", "display"

    if "CSI" in pid_u or "CSI" in tokens or "MIPI_CSI" in combined:
        return f"{pid} · MIPI-CSI", "display"

    if "GPIO" in combined or "HAT" in tokens:
        if "40P" in combined or "GPIO40" in combined or "40" in tokens:
            return f"{pid} · GPIO 40P", "bus"
        return f"{pid} · GPIO", "bus"

    if "FAN" in pid_tokens or "FAN" in tokens:
        return f"{pid} · FAN", "power"

    if "UART" in combined:
        return f"{pid} · UART", "bus"

    if "SWD" in tokens:
        return f"{pid} · SWD", "bus"

    if "JTAG" in tokens:
        return f"{pid} · JTAG", "bus"

    if "PHOENIX" in combined or "TERMINAL" in combined:
        return f"{pid} · Terminal Block", "io"

    if "JST" in tokens or "JST_" in combined:
        return f"{pid} · JST Header", "bus"

    return f"{pid} ({cat})", "generic"


def build_port_labels(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate contract-driven 3D port callout anchors pulled clear of metallic port apertures.

    Side-wall ports pin their leader anchor at the top or bottom lip midpoint and pull the label
    both outward along the wall normal and vertically away along +Z / -Z (alternating across
    adjacent ports on the same wall) so floating capsules never obscure USB-C / Micro-HDMI faces.
    """
    valid_ports = [p for p in contract.get("ports", []) if isinstance(p.get("bbox_mm"), dict)]

    # Group top-mounted side ports per wall sorted along their tangent axis for alternating up/down tiers
    side_tiers: dict[str, str] = {}
    side_z_lifts: dict[str, float] = {}
    for side_dir in ("east", "west", "south", "north"):
        group = [
            p
            for p in valid_ports
            if str(p.get("direction") or "").strip().lower() == side_dir and str(p.get("side") or "top") != "bottom"
        ]
        if side_dir in ("south", "north"):
            group.sort(key=lambda p: 0.5 * (float(p["bbox_mm"]["xmin"]) + float(p["bbox_mm"]["xmax"])))
        else:
            group.sort(key=lambda p: 0.5 * (float(p["bbox_mm"]["ymin"]) + float(p["bbox_mm"]["ymax"])))

        up_coords: list[float] = []
        for idx, p in enumerate(group):
            bb = p["bbox_mm"]
            s_c = (
                0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
                if side_dir in ("south", "north")
                else 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
            )
            if idx % 2 == 0:
                side_tiers[str(p["id"])] = "up"
                close_up = any(abs(s_c - prev_s) < 15.0 for prev_s in up_coords)
                side_z_lifts[str(p["id"])] = 10.5 if close_up else 7.5
                up_coords.append(s_c)
            else:
                side_tiers[str(p["id"])] = "down"
                side_z_lifts[str(p["id"])] = -5.2

    # Stagger closely adjacent top-surface ports along +Z so Iso-view callouts never stack
    top_ports = [p for p in valid_ports if str(p.get("direction") or "top").strip().lower() == "top"]
    top_ports.sort(key=lambda p: (float(p["bbox_mm"]["xmin"]), float(p["bbox_mm"]["ymin"])))
    top_z_lifts: dict[str, float] = {}
    placed_top: list[tuple[float, float, float]] = []
    for p in top_ports:
        bb = p["bbox_mm"]
        cx = 0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
        cy = 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
        lift = 5.5
        if any(((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 < 10.0 and abs(plift - lift) < 2.0 for px, py, plift in placed_top):
            lift = 9.5
        top_z_lifts[str(p["id"])] = lift
        placed_top.append((cx, cy, lift))

    labels: list[dict[str, Any]] = []
    for p in valid_ports:
        pid = str(p["id"])
        bb = p["bbox_mm"]
        prof = p.get("opening_profile")
        direction = str(p.get("direction") or "top").strip().lower()
        side_mount = str(p.get("side") or "top").strip().lower()
        normal = _DIRECTION_NORMALS.get(direction, [0.0, 0.0, 1.0])

        cx = 0.5 * (float(bb["xmin"]) + float(bb["xmax"]))
        cy = 0.5 * (float(bb["ymin"]) + float(bb["ymax"]))
        z_lo = float(prof["z_min_mm"]) if prof else float(bb["zmin"])
        z_hi = float(prof["z_max_mm"]) if prof else float(bb["zmax"])

        if direction in ("east", "west", "north", "south"):
            if side_mount == "bottom":
                tier = "down"
                z_anchor = z_lo
                z_lift = -4.5
            else:
                tier = side_tiers.get(pid, "up")
                z_anchor = z_hi if tier == "up" else z_lo
                z_lift = side_z_lifts.get(pid, 7.5 if tier == "up" else -5.2)

            out_off = 3.2
            if direction == "east":
                anchor = [float(bb["xmax"]), float(prof["center_s_mm"]) if prof else cy, z_anchor]
            elif direction == "west":
                anchor = [float(bb["xmin"]), float(prof["center_s_mm"]) if prof else cy, z_anchor]
            elif direction == "north":
                anchor = [float(prof["center_s_mm"]) if prof else cx, float(bb["ymax"]), z_anchor]
            else:
                anchor = [float(prof["center_s_mm"]) if prof else cx, float(bb["ymin"]), z_anchor]

            label_anchor = [
                anchor[0] + normal[0] * out_off,
                anchor[1] + normal[1] * out_off,
                anchor[2] + z_lift,
            ]
        elif direction == "bottom":
            anchor = [cx, cy, float(bb["zmin"])]
            label_anchor = [cx, cy, float(bb["zmin"]) - 5.5]
        else:
            anchor = [cx, cy, float(bb["zmax"])]
            label_anchor = [cx, cy, float(bb["zmax"]) + top_z_lifts.get(pid, 5.5)]

        label_text, tone = format_port_label(p)
        labels.append(
            {
                "id": pid,
                "label": label_text,
                "category": str(p.get("category") or "port"),
                "tone": tone,
                "direction": direction,
                "actuation_direction": p.get("actuation_direction"),
                "anchor_mm": [round(v, 3) for v in anchor],
                "label_anchor_mm": [round(v, 3) for v in label_anchor],
                "normal": normal,
            }
        )
    return labels


def build_webgl_viewer(
    contract: dict[str, Any],
    process_bundles: dict[str, dict[str, Any]],
    output_html: str | Path,
) -> Path:
    """Generate a self-contained interactive WebGL PBR HTML viewer for one or all processes.

    ``process_bundles`` maps process key (e.g. 'fdm_3d_print', 'cnc_3axis', 'sheet_metal') to:
        {
            "title": str,
            "material": str,
            "solids": dict[str, cq.Shape],
            "metrics": dict,
            "dfm": dict,
            "verification": dict,
        }
    """
    pcb_meshes, pcb_meta = _pack_pcb_meshes(contract)

    proc_payload: dict[str, Any] = {}
    for pkey, bundle in process_bundles.items():
        meshes: list[dict[str, Any]] = []
        for sname, shape in bundle["solids"].items():
            st = _enclosure_part_style(pkey, sname)
            enc = _encode_mesh_arrays(shape, tolerance=0.09)
            meshes.append(
                {
                    "id": sname,
                    "label": st["label"],
                    "color": st["color"],
                    "metalness": st["metalness"],
                    "roughness": st["roughness"],
                    "emissive": st.get("emissive", [0.0, 0.0, 0.0]),
                    "alpha": float(st.get("alpha", 1.0)),
                    "is_optical": bool(st.get("is_optical", False)),
                    "is_hardware": bool(st.get("is_hardware", False)),
                    "explode_z": st["explode_z"],
                    "is_shell": st["is_shell"],
                    **enc,
                }
            )
        proc_payload[pkey] = {
            "key": pkey,
            "title": bundle.get("title", pkey),
            "material": bundle.get("material", ""),
            "metrics": bundle.get("metrics", {}),
            "dfm": bundle.get("dfm", {}),
            "verification": bundle.get("verification", {}),
            "meshes": meshes,
        }

    board = contract["board"]
    port_labels = build_port_labels(contract)
    scene_data = {
        "board_name": contract["source"]["board_name"],
        "contract_sha256": contract["contract_sha256"],
        "board_mm": [board["width_mm"], board["height_mm"], board["thickness_mm"]],
        "component_count": board["component_count"],
        "pcb_model_meta": pcb_meta,
        "pcb_meshes": pcb_meshes,
        "port_labels": port_labels,
        "processes": proc_payload,
        "process_order": list(proc_payload.keys()),
    }

    html = _HTML_TEMPLATE.replace("__SCENE_DATA_JSON__", json.dumps(scene_data, separators=(",", ":")))
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI-MCAD · WebGL PBR Electromechanical Assembly Inspector</title>
<style>
  :root {
    --bg: #0b111b;
    --panel: #111827;
    --card: #182234;
    --border: #263449;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pass: #22c55e;
    --fail: #ef4444;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  header {
    height: 54px;
    background: linear-gradient(90deg, #0f172a 0%, #132238 100%);
    border-bottom: 1px solid var(--border);
    padding: 0 18px;
    display: flex;
    align-items: center;
    gap: 14px;
    flex-shrink: 0;
  }
  .logo {
    display: flex;
    align-items: center;
    gap: 9px;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: 0.5px;
  }
  .logo-badge {
    width: 14px;
    height: 20px;
    background: linear-gradient(135deg, #38bdf8, #2dd4bf);
    transform: skew(-14deg);
    border-radius: 2px;
  }
  .meta-pill {
    font-size: 12px;
    color: var(--muted);
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--border);
    padding: 3px 9px;
    border-radius: 999px;
    font-family: ui-monospace, Consolas, monospace;
  }
  .proc-tabs {
    margin-left: auto;
    display: flex;
    gap: 6px;
  }
  .proc-btn {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .proc-btn:hover { border-color: var(--accent); }
  .proc-btn.active {
    background: linear-gradient(135deg, #0284c7, #0ea5e9);
    border-color: #38bdf8;
    color: #fff;
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.35);
  }
  main {
    flex: 1;
    display: flex;
    min-height: 0;
  }
  .viewport-wrap {
    flex: 1;
    position: relative;
    min-width: 0;
    background: radial-gradient(circle at 50% 42%, #1a273b 0%, #0b111b 78%);
  }
  #glCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  #glCanvas:active { cursor: grabbing; }
  .label-overlay {
    position: absolute;
    inset: 0;
    pointer-events: none;
    overflow: hidden;
    z-index: 6;
  }
  .label-lines {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    overflow: visible;
  }
  .label-layer {
    position: absolute;
    inset: 0;
  }
  .port-pill {
    position: absolute;
    left: 0;
    top: 0;
    transform: translate(-50%, -50%);
    background: rgba(11, 17, 27, 0.86);
    backdrop-filter: blur(4px);
    color: #f1f5f9;
    border: 1px solid #475569;
    border-radius: 999px;
    padding: 2px 8px 2px 7px;
    font-family: ui-monospace, Consolas, "SFMono-Regular", monospace;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.35;
    white-space: nowrap;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
    display: flex;
    align-items: center;
    gap: 5px;
    will-change: transform;
  }
  .port-pill .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .port-pill.tone-display { border-color: rgba(34, 211, 238, 0.78); color: #cffafe; }
  .port-pill.tone-display .dot { background: #22d3ee; }
  .port-pill.tone-power { border-color: rgba(251, 191, 36, 0.80); color: #fef3c7; }
  .port-pill.tone-power .dot { background: #fbbf24; }
  .port-pill.tone-io { border-color: rgba(96, 165, 250, 0.78); color: #dbeafe; }
  .port-pill.tone-io .dot { background: #60a5fa; }
  .port-pill.tone-control { border-color: rgba(52, 211, 153, 0.80); color: #d1fae5; }
  .port-pill.tone-control .dot { background: #34d399; }
  .port-pill.tone-storage { border-color: rgba(167, 139, 250, 0.78); color: #ede9fe; }
  .port-pill.tone-storage .dot { background: #a78bfa; }
  .port-pill.tone-bus { border-color: rgba(129, 140, 248, 0.78); color: #e0e7ff; }
  .port-pill.tone-bus .dot { background: #818cf8; }
  .port-pill.tone-generic { border-color: rgba(148, 163, 184, 0.72); color: #e2e8f0; }
  .port-pill.tone-generic .dot { background: #94a3b8; }
  .cam-bar {
    position: absolute;
    top: 14px;
    left: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    z-index: 10;
  }
  .cam-btn {
    background: rgba(15, 23, 42, 0.82);
    backdrop-filter: blur(8px);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .cam-btn:hover, .cam-btn.active {
    background: #0284c7;
    border-color: #38bdf8;
    color: #fff;
  }
  .hud-bottom {
    position: absolute;
    left: 14px;
    bottom: 12px;
    display: flex;
    gap: 10px;
    align-items: center;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(6px);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 7px;
    font-size: 12px;
    color: var(--muted);
    pointer-events: none;
  }
  .hud-status {
    position: absolute;
    top: 14px;
    right: 14px;
    background: rgba(15, 23, 42, 0.86);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 13px;
    font-size: 12px;
    min-width: 210px;
    z-index: 10;
  }
  .badge-pass { color: var(--pass); font-weight: 700; }
  .badge-fail { color: var(--fail); font-weight: 700; }
  aside {
    width: 332px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    overflow-y: auto;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    flex-shrink: 0;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px;
  }
  .card h3 {
    font-size: 13px;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 10px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }
  .ctrl-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 12.5px;
  }
  .ctrl-row:last-child { margin-bottom: 0; }
  .val-tag {
    font-family: ui-monospace, Consolas, monospace;
    color: #7dd3fc;
    font-size: 12px;
    min-width: 56px;
    text-align: right;
  }
  input[type="range"] {
    width: 100%;
    accent-color: #38bdf8;
    margin-bottom: 8px;
  }
  .quick-row {
    display: flex;
    gap: 6px;
    margin-top: 4px;
    flex-wrap: wrap;
  }
  .mini-btn {
    flex: 1;
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 7px;
    font-size: 11.5px;
    cursor: pointer;
    white-space: nowrap;
  }
  .mini-btn:hover, .mini-btn.on {
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.16);
    color: #fff;
  }
  .metric-grid {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 6px 10px;
    font-size: 12px;
  }
  .metric-grid .k { color: var(--muted); }
  .metric-grid .v { font-family: ui-monospace, Consolas, monospace; text-align: right; }
  .check-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 11.5px;
    margin-top: 6px;
  }
  .check-item {
    background: rgba(15,23,42,0.65);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    line-height: 1.4;
  }
  .check-item.ok { border-left: 3px solid var(--pass); }
  .check-item.bad { border-left: 3px solid var(--fail); }
  .err-banner {
    display: none;
    position: absolute;
    inset: 20px;
    background: rgba(127, 29, 29, 0.94);
    color: #fff;
    padding: 20px;
    border-radius: 10px;
    font-family: monospace;
    z-index: 99;
  }
</style>
</head>
<body>
<header>
  <div class="logo"><span class="logo-badge"></span>AI-MCAD <span style="font-weight:400;color:#94a3b8">PBR 机电联合检视器</span></div>
  <span class="meta-pill" id="boardPill"></span>
  <span class="meta-pill" id="shaPill"></span>
  <div class="proc-tabs" id="procTabs"></div>
</header>
<main>
  <div class="viewport-wrap">
    <canvas id="glCanvas"></canvas>
    <div class="label-overlay" id="labelOverlay">
      <svg class="label-lines" id="labelLines"></svg>
      <div class="label-layer" id="labelLayer"></div>
    </div>
    <div class="cam-bar">
      <button class="cam-btn active" data-view="iso">等轴测 Iso</button>
      <button class="cam-btn" data-view="top">俯视 Top</button>
      <button class="cam-btn" data-view="east">东侧 East</button>
      <button class="cam-btn" data-view="south">南侧 South</button>
      <button class="cam-btn" data-view="west">西侧 West</button>
      <button class="cam-btn" data-view="bottom">仰视 Bottom</button>
      <button class="cam-btn" id="btnReset">复位</button>
    </div>
    <div class="hud-status" id="hudStatus"></div>
    <div class="hud-bottom">
      <span>左键拖拽旋转 · 右键/Shift拖拽平移 · 滚轮缩放</span>
      <span id="fpsInfo">WebGL PBR Ready</span>
    </div>
    <div class="err-banner" id="errBanner"></div>
  </div>
  <aside>
    <div class="card">
      <h3>透视与爆炸视图</h3>
      <div class="ctrl-row" style="flex-wrap:wrap;gap:6px 10px">
        <label><input type="checkbox" id="chkShowShell" checked /> 显示外壳</label>
        <label><input type="checkbox" id="chkShowHardware" checked /> 显示紧固件与辅料</label>
        <label><input type="checkbox" id="chkShowPcb" checked /> <span id="lblShowPcb">显示 PCB</span></label>
        <label><input type="checkbox" id="chkShowLabels" checked /> Port Labels</label>
      </div>
      <div class="ctrl-row">
        <span>外壳不透明度</span>
        <span class="val-tag" id="valOpacity">100%</span>
      </div>
      <input type="range" id="rngOpacity" min="5" max="100" value="100" />
      <div class="quick-row" style="margin-bottom:10px">
        <button class="mini-btn on" id="btnOpaque">实体 100%</button>
        <button class="mini-btn" id="btnXray">透明透视 35%</button>
        <button class="mini-btn" id="btnGhost">极轻 18%</button>
      </div>
      <div class="ctrl-row">
        <span>爆炸分解距离</span>
        <span class="val-tag" id="valExplode">0%</span>
      </div>
      <input type="range" id="rngExplode" min="0" max="100" value="0" />
      <div class="quick-row">
        <button class="mini-btn on" id="btnAssembled">装配态 0%</button>
        <button class="mini-btn" id="btnExplodeHalf">半爆炸 55%</button>
        <button class="mini-btn" id="btnExplodeFull">全爆炸 100%</button>
      </div>
    </div>

    <div class="card">
      <h3>XYZ 实时剖切面</h3>
      <div class="ctrl-row">
        <label><input type="checkbox" id="chkClipX" /> X 剖切 (东西向)</label>
        <span class="val-tag" id="valClipX">42.5 mm</span>
      </div>
      <input type="range" id="rngClipX" min="-10" max="96" step="0.5" value="42.5" />

      <div class="ctrl-row">
        <label><input type="checkbox" id="chkClipY" /> Y 剖切 (南北向)</label>
        <span class="val-tag" id="valClipY">31.0 mm</span>
      </div>
      <input type="range" id="rngClipY" min="-10" max="66" step="0.5" value="31.0" />

      <div class="ctrl-row">
        <label><input type="checkbox" id="chkClipZ" /> Z 剖切 (垂直向)</label>
        <span class="val-tag" id="valClipZ">10.0 mm</span>
      </div>
      <input type="range" id="rngClipZ" min="-10" max="30" step="0.5" value="10.0" />

      <div class="quick-row">
        <button class="mini-btn" id="btnSliceSoc">剖切 U_SOC / U_DRAM</button>
        <button class="mini-btn" id="btnClearClip">关闭全部剖切</button>
      </div>
    </div>

    <div class="card">
      <h3>机电联合验证 (OpenCASCADE B-Rep)</h3>
      <div class="metric-grid" id="verifyMetrics"></div>
    </div>

    <div class="card">
      <h3>工艺真实 DFM 审查</h3>
      <div class="check-list" id="dfmList"></div>
    </div>
  </aside>
</main>

<script>
"use strict";
const SCENE = __SCENE_DATA_JSON__;

// --- Base64 Float32 decoder ---
function b64ToF32(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

// --- Minimal 3D Matrix Math (column-major Float32Array) ---
function mat4Identity() {
  const m = new Float32Array(16);
  m[0]=m[5]=m[10]=m[15]=1;
  return m;
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    }
  }
  return o;
}
function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}
function mat4LookAt(eye, target, up) {
  let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  const m = new Float32Array(16);
  m[0]=xx; m[1]=yx; m[2]=zx; m[3]=0;
  m[4]=xy; m[5]=yy; m[6]=zy; m[7]=0;
  m[8]=xz; m[9]=yz; m[10]=zz; m[11]=0;
  m[12]=-(xx*eye[0]+xy*eye[1]+xz*eye[2]);
  m[13]=-(yx*eye[0]+yy*eye[1]+yz*eye[2]);
  m[14]=-(zx*eye[0]+zy*eye[1]+zz*eye[2]);
  m[15]=1;
  return m;
}
function mat4Translate(x, y, z) {
  const m = mat4Identity();
  m[12]=x; m[13]=y; m[14]=z;
  return m;
}

// --- WebGL PBR Shaders (GLSL ES 1.00 compatible with both WebGL1 & WebGL2) ---
const VS_SRC = `
precision highp float;
attribute vec3 aPosition;
attribute vec3 aNormal;
uniform mat4 uModel;
uniform mat4 uViewProj;
varying vec3 vWorldPos;
varying vec3 vNormal;
void main() {
  vec4 wp = uModel * vec4(aPosition, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(mat3(uModel) * aNormal);
  gl_Position = uViewProj * wp;
}
`;

const FS_SRC = `
precision highp float;
varying vec3 vWorldPos;
varying vec3 vNormal;

uniform vec3 uCamPos;
uniform vec3 uBaseColor;
uniform vec3 uEmissive;
uniform float uMetalness;
uniform float uRoughness;
uniform float uAlpha;
uniform vec3 uClipEnabled;
uniform vec3 uClipVals;
uniform float uIsGrid;

const float PI = 3.14159265359;

float D_GGX(float NoH, float a) {
  float a2 = a * a;
  float d = (NoH * NoH) * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 0.0001);
}
float G_SchlickGGX(float NoV, float k) {
  return NoV / max(NoV * (1.0 - k) + k, 0.0001);
}
float G_Smith(float NoV, float NoL, float rough) {
  float r = rough + 1.0;
  float k = (r * r) / 8.0;
  return G_SchlickGGX(NoV, k) * G_SchlickGGX(NoL, k);
}
vec3 F_Schlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
vec3 evalLight(vec3 L, vec3 radiance, vec3 N, vec3 V, vec3 albedo, float metal, float rough, vec3 F0) {
  float NoL = max(dot(N, L), 0.0);
  if (NoL <= 0.0) return vec3(0.0);
  vec3 H = normalize(V + L);
  float NoV = max(dot(N, V), 0.001);
  float NoH = max(dot(N, H), 0.0);
  float HoV = max(dot(H, V), 0.0);
  float a = max(rough * rough, 0.04);
  float D = D_GGX(NoH, a);
  float G = G_Smith(NoV, NoL, rough);
  vec3 F = F_Schlick(HoV, F0);
  vec3 spec = (D * G * F) / max(4.0 * NoV * NoL, 0.001);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
  return (kD * albedo / PI + spec) * radiance * NoL;
}

void main() {
  if (uIsGrid > 0.5) {
    gl_FragColor = vec4(uBaseColor, uAlpha);
    return;
  }
  if (uClipEnabled.x > 0.5 && vWorldPos.x > uClipVals.x) discard;
  if (uClipEnabled.y > 0.5 && vWorldPos.y > uClipVals.y) discard;
  if (uClipEnabled.z > 0.5 && vWorldPos.z > uClipVals.z) discard;

  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  bool backFacing = !gl_FrontFacing;
  if (backFacing) {
    N = -N;
  }

  vec3 albedo = uBaseColor;
  float metal = uMetalness;
  float rough = uRoughness;
  // Subtle CAD cross-section highlight on interior faces exposed by clipping planes
  if (backFacing && (uClipEnabled.x + uClipEnabled.y + uClipEnabled.z) > 0.5) {
    albedo = mix(albedo, vec3(0.98, 0.52, 0.14), 0.42);
    rough = 0.65;
    metal = 0.1;
  }

  vec3 F0 = mix(vec3(0.04), albedo, metal);
  vec3 color = vec3(0.0);
  // 3-point studio lighting (key warm white, cool sky fill, crisp rim)
  color += evalLight(normalize(vec3(0.65, -0.55, 0.85)), vec3(2.55, 2.50, 2.42), N, V, albedo, metal, rough, F0);
  color += evalLight(normalize(vec3(-0.75, 0.65, 0.45)), vec3(1.15, 1.32, 1.60), N, V, albedo, metal, rough, F0);
  color += evalLight(normalize(vec3(0.15, 0.85, -0.50)), vec3(0.75, 0.88, 1.05), N, V, albedo, metal, rough, F0);

  // Hemisphere IBL ambient + specular reflection hint + emissive (e.g. AI-EDA LED glow)
  float hemi = 0.5 + 0.5 * N.z;
  vec3 ambSky = mix(vec3(0.14, 0.17, 0.22), vec3(0.32, 0.39, 0.48), hemi);
  vec3 R = reflect(-V, N);
  float envSpec = pow(clamp(0.5 + 0.5 * R.z, 0.0, 1.0), 3.0);
  color += albedo * (1.0 - metal * 0.65) * ambSky * 0.95 + F0 * envSpec * (1.0 - rough * 0.7) * 0.55 + uEmissive;

  // ACES Filmic tone mapping + sRGB gamma
  color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
  color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
  gl_FragColor = vec4(color, uAlpha);
}
`;

// --- Initialize WebGL ---
const canvas = document.getElementById("glCanvas");
const errBanner = document.getElementById("errBanner");
function showErr(msg) {
  errBanner.style.display = "block";
  errBanner.textContent = "WebGL Error: " + msg;
}
const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true })
        || canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: true });
if (!gl) {
  showErr("WebGL context unavailable in this browser.");
  throw new Error("WebGL context unavailable");
}

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    showErr(log);
    throw new Error(log);
  }
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, VS_SRC));
gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, FS_SRC));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
  const log = gl.getProgramInfoLog(prog);
  showErr(log);
  throw new Error(log);
}
gl.useProgram(prog);

const loc = {
  aPos: gl.getAttribLocation(prog, "aPosition"),
  aNrm: gl.getAttribLocation(prog, "aNormal"),
  uModel: gl.getUniformLocation(prog, "uModel"),
  uViewProj: gl.getUniformLocation(prog, "uViewProj"),
  uCamPos: gl.getUniformLocation(prog, "uCamPos"),
  uBaseColor: gl.getUniformLocation(prog, "uBaseColor"),
  uEmissive: gl.getUniformLocation(prog, "uEmissive"),
  uMetalness: gl.getUniformLocation(prog, "uMetalness"),
  uRoughness: gl.getUniformLocation(prog, "uRoughness"),
  uAlpha: gl.getUniformLocation(prog, "uAlpha"),
  uClipEnabled: gl.getUniformLocation(prog, "uClipEnabled"),
  uClipVals: gl.getUniformLocation(prog, "uClipVals"),
  uIsGrid: gl.getUniformLocation(prog, "uIsGrid"),
};

function uploadMesh(item) {
  const pos = b64ToF32(item.positions_b64);
  const nrm = b64ToF32(item.normals_b64);
  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  const nrmBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
  gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
  return {
    id: item.id,
    label: item.label,
    color: item.color,
    emissive: item.emissive || [0, 0, 0],
    metalness: item.metalness,
    roughness: item.roughness,
    alpha: item.alpha !== undefined ? item.alpha : 1.0,
    isOptical: !!item.is_optical,
    isHardware: !!item.is_hardware,
    explodeZ: item.explode_z || 0,
    isShell: !!item.is_shell,
    count: item.vertex_count,
    posBuf,
    nrmBuf,
  };
}

// Build reference studio floor grid lines at Z = -12 mm
function createGridBuffer() {
  const lines = [];
  const z = -12.0;
  for (let x = -30; x <= 120; x += 10) {
    lines.push(x, -30, z, x, 90, z);
  }
  for (let y = -30; y <= 90; y += 10) {
    lines.push(-30, y, z, 120, y, z);
  }
  const arr = new Float32Array(lines);
  const nrm = new Float32Array(lines.length);
  for (let i = 2; i < nrm.length; i += 3) nrm[i] = 1;
  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
  const nrmBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
  gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
  return { posBuf, nrmBuf, count: arr.length / 3 };
}

const gridGeo = createGridBuffer();
const pcbGpuMeshes = SCENE.pcb_meshes.map(uploadMesh);
const procGpuMeshes = {};
for (const k of SCENE.process_order) {
  procGpuMeshes[k] = SCENE.processes[k].meshes.map(uploadMesh);
}

// --- Interactive State ---
const state = {
  activeProc: SCENE.process_order[0],
  showShell: true,
  showHardware: true,
  showPcb: true,
  showLabels: true,
  opacity: 1.0,
  explode: 0.0,
  clipXOn: false, clipXVal: 42.5,
  clipYOn: false, clipYVal: 31.0,
  clipZOn: false, clipZVal: 10.0,
  target: [SCENE.board_mm[0] * 0.5, SCENE.board_mm[1] * 0.5, 6.0],
  yaw: -0.78,
  pitch: 0.52,
  dist: 155.0,
};

let needsDraw = true;
function requestDraw() { needsDraw = true; }

// --- Contract-driven 3D Port Callout Overlay (100% offline SVG + DOM) ---
const TONE_STROKES = {
  display: "#22d3ee",
  power: "#fbbf24",
  io: "#60a5fa",
  control: "#34d399",
  storage: "#a78bfa",
  bus: "#818cf8",
  generic: "#94a3b8",
};
const PORT_LABELS = Array.isArray(SCENE.port_labels) ? SCENE.port_labels : [];
const labelOverlayEl = document.getElementById("labelOverlay");
const labelLinesEl = document.getElementById("labelLines");
const labelLayerEl = document.getElementById("labelLayer");
const SVG_NS = "http://www.w3.org/2000/svg";

const labelNodes = PORT_LABELS.map(item => {
  const stroke = TONE_STROKES[item.tone] || TONE_STROKES.generic;
  const line = document.createElementNS(SVG_NS, "line");
  line.setAttribute("stroke", stroke);
  line.setAttribute("stroke-width", "1.2");
  line.setAttribute("stroke-opacity", "0.82");
  line.setAttribute("stroke-linecap", "round");
  line.style.display = "none";
  labelLinesEl.appendChild(line);

  const dot = document.createElementNS(SVG_NS, "circle");
  dot.setAttribute("r", "2.6");
  dot.setAttribute("fill", stroke);
  dot.setAttribute("stroke", "#0b111b");
  dot.setAttribute("stroke-width", "1.0");
  dot.style.display = "none";
  labelLinesEl.appendChild(dot);

  const pill = document.createElement("div");
  pill.className = "port-pill tone-" + (item.tone || "generic");
  pill.dataset.portId = item.id;
  const dotSpan = document.createElement("span");
  dotSpan.className = "dot";
  const textSpan = document.createElement("span");
  textSpan.textContent = item.label;
  pill.appendChild(dotSpan);
  pill.appendChild(textSpan);
  pill.style.display = "none";
  labelLayerEl.appendChild(pill);

  return {
    item,
    line,
    dot,
    pill,
    estW: Math.max(66, item.label.length * 6.7 + 22),
    estH: 21,
  };
});

function projectToScreen(pt, vp, cssW, cssH) {
  const x = pt[0], y = pt[1], z = pt[2];
  const cx = vp[0]*x + vp[4]*y + vp[8]*z + vp[12];
  const cy = vp[1]*x + vp[5]*y + vp[9]*z + vp[13];
  const cz = vp[2]*x + vp[6]*y + vp[10]*z + vp[14];
  const cw = vp[3]*x + vp[7]*y + vp[11]*z + vp[15];
  if (cw <= 0.001) return null;
  const ndcX = cx / cw, ndcY = cy / cw, ndcZ = cz / cw;
  if (ndcZ < -1.0 || ndcZ > 1.0) return null;
  return {
    x: (ndcX * 0.5 + 0.5) * cssW,
    y: (0.5 - ndcY * 0.5) * cssH,
    depth: ndcZ,
  };
}

function updatePortLabels(vp, camPos) {
  if (!state.showLabels || !PORT_LABELS.length) {
    labelOverlayEl.style.display = "none";
    return;
  }
  labelOverlayEl.style.display = "block";
  const cssW = canvas.clientWidth || 1;
  const cssH = canvas.clientHeight || 1;
  const visible = [];

  for (const node of labelNodes) {
    const it = node.item;
    const a = it.anchor_mm;
    const la = it.label_anchor_mm;
    const n = it.normal || [0, 0, 1];

    // Hide labels whose anchor is cut away by active clipping planes
    if (
      (state.clipXOn && a[0] > state.clipXVal) ||
      (state.clipYOn && a[1] > state.clipYVal) ||
      (state.clipZOn && a[2] > state.clipZVal)
    ) {
      node.pill.style.display = "none";
      node.line.style.display = "none";
      node.dot.style.display = "none";
      continue;
    }

    // Back-face culling: automatically hide labels facing away from camera
    const vx = camPos[0] - a[0], vy = camPos[1] - a[1], vz = camPos[2] - a[2];
    const vLen = Math.hypot(vx, vy, vz) || 1.0;
    const facing = (n[0] * vx + n[1] * vy + n[2] * vz) / vLen;
    if (facing < -0.14) {
      node.pill.style.display = "none";
      node.line.style.display = "none";
      node.dot.style.display = "none";
      continue;
    }

    const pa = projectToScreen(a, vp, cssW, cssH);
    const pl = projectToScreen(la, vp, cssW, cssH);
    if (!pa || !pl || pa.x < -30 || pa.x > cssW + 30 || pa.y < -30 || pa.y > cssH + 30) {
      node.pill.style.display = "none";
      node.line.style.display = "none";
      node.dot.style.display = "none";
      continue;
    }

    let dx = pl.x - pa.x;
    let dy = pl.y - pa.y;
    const dLen = Math.hypot(dx, dy);
    let lx = pl.x;
    let ly = pl.y;
    // Guarantee a crisp visible leader stub even when viewing dead-on along the port normal
    const minLeader = 20.0;
    if (dLen < minLeader) {
      if (dLen > 0.5) {
        lx = pa.x + (dx / dLen) * minLeader;
        ly = pa.y + (dy / dLen) * minLeader;
      } else {
        ly = pa.y - minLeader;
      }
    }

    visible.push({
      node,
      ax: pa.x,
      ay: pa.y,
      lx,
      ly,
      origY: ly,
      w: node.estW,
      h: node.estH,
    });
  }

  // Deterministic lightweight vertical anti-overlap staggering (keeps tight South USB-C / HDMI0 / HDMI1 legible)
  visible.sort((u, v) => (u.origY - v.origY) || (u.lx - v.lx) || u.node.item.id.localeCompare(v.node.item.id));
  const padX = 6.0;
  const padY = 4.0;
  for (let iter = 0; iter < 6; iter++) {
    let moved = false;
    for (let i = 0; i < visible.length; i++) {
      for (let j = i + 1; j < visible.length; j++) {
        const a = visible[i];
        const b = visible[j];
        const minDx = (a.w + b.w) * 0.5 + padX;
        const minDy = (a.h + b.h) * 0.5 + padY;
        if (Math.abs(a.lx - b.lx) < minDx && Math.abs(a.ly - b.ly) < minDy) {
          const push = (minDy - Math.abs(a.ly - b.ly)) * 0.52 + 0.5;
          if (a.ly <= b.ly) {
            a.ly -= push;
            b.ly += push;
          } else {
            a.ly += push;
            b.ly -= push;
          }
          moved = true;
        }
      }
    }
    for (const v of visible) {
      const halfW = v.w * 0.5 + 8;
      v.lx = Math.max(halfW, Math.min(cssW - halfW, v.lx));
      v.ly = Math.max(58, Math.min(cssH - 44, v.ly));
    }
    if (!moved) break;
  }

  for (const v of visible) {
    const n = v.node;
    n.pill.style.display = "flex";
    n.pill.style.transform = `translate(${v.lx.toFixed(1)}px, ${v.ly.toFixed(1)}px) translate(-50%, -50%)`;
    n.line.style.display = "block";
    n.line.setAttribute("x1", v.ax.toFixed(1));
    n.line.setAttribute("y1", v.ay.toFixed(1));
    n.line.setAttribute("x2", v.lx.toFixed(1));
    n.line.setAttribute("y2", v.ly.toFixed(1));
    n.dot.style.display = "block";
    n.dot.setAttribute("cx", v.ax.toFixed(1));
    n.dot.setAttribute("cy", v.ay.toFixed(1));
  }
}

// --- Populate UI Header & Process Tabs ---
document.getElementById("boardPill").textContent =
  `${SCENE.board_name} · ${SCENE.board_mm[0]}×${SCENE.board_mm[1]}×${SCENE.board_mm[2]} mm · ${SCENE.component_count} 器件`;
document.getElementById("shaPill").textContent = "SHA256 " + SCENE.contract_sha256.slice(0, 12);
document.getElementById("lblShowPcb").textContent = `显示 PCB (${SCENE.component_count}器件)`;

const tabsEl = document.getElementById("procTabs");
for (const k of SCENE.process_order) {
  const b = document.createElement("button");
  b.className = "proc-btn" + (k === state.activeProc ? " active" : "");
  b.dataset.proc = k;
  b.textContent = SCENE.processes[k].title;
  b.onclick = () => selectProcess(k);
  tabsEl.appendChild(b);
}

function selectProcess(key) {
  state.activeProc = key;
  for (const el of tabsEl.querySelectorAll(".proc-btn")) {
    el.classList.toggle("active", el.dataset.proc === key);
  }
  updateInfoPanels();
  requestDraw();
}

function updateInfoPanels() {
  const p = SCENE.processes[state.activeProc];
  const v = p.verification || {};
  const d = p.dfm || {};
  const m = p.metrics || {};

  const iv = v.interference_volume_mm3 !== undefined ? v.interference_volume_mm3.toFixed(4) : "N/A";
  const coax = v.mounting_coaxiality ? v.mounting_coaxiality.max_eccentricity_mm.toFixed(4) + " mm" : "N/A";
  const allOk = !!(v.passed && d.passed);

  const massShow = m.total_assembly_mass_g ?? m.total_mass_g ?? "-";
  const bomSum = m.mechanical_bom || {};
  const bomBadge = bomSum.total_parts_count
    ? ` · ${bomSum.total_parts_count} 件结构件 (含 ${bomSum.hardware_parts_count ?? 0} 紧固件/辅料)`
    : "";

  document.getElementById("hudStatus").innerHTML = `
    <div style="font-weight:700;margin-bottom:4px">${p.title}</div>
    <div style="color:#94a3b8;margin-bottom:5px">${p.material} · ${massShow} g${bomBadge}</div>
    <div>状态: <span class="${allOk ? "badge-pass" : "badge-fail"}">${allOk ? "PASS · 零干涉 · 真DFM通过" : "CHECK REQUIRED"}</span></div>
    <div style="font-family:monospace;margin-top:3px;color:#cbd5e1">B-Rep 干涉: ${iv} mm³</div>
  `;

  const pm = SCENE.pcb_model_meta || {};
  const pcbTag = pm.source === "ai-eda-native-glb"
    ? `AI-EDA 原生 GLB (${pm.triangles} 面 · ${pm.materials} 材质)`
    : `B-Rep 包络 (${pm.triangles || 0} 面)`;

  const rows = [
    ["PCB 3D 几何来源", `<span style="color:#38bdf8">${pcbTag}</span>`],
    ["PCB 干涉体积 (" + SCENE.component_count + "器件)", `<span class="${v.interference_volume_mm3 === 0 ? "badge-pass" : "badge-fail"}">${iv} mm³</span>`],
    ["壳体自干涉体积", `${(v.self_interference_volume_mm3 ?? 0).toFixed(4)} mm³`],
    ["安装孔同轴度偏差", coax],
    ["接口开窗净距校验", v.port_clearances?.passed ? '<span class="badge-pass">PASS</span>' : '<span class="badge-fail">FAIL</span>'],
  ];
  if (v.companion_step_verification) {
    const cs = v.companion_step_verification;
    rows.push(["商业 STEP 复验 (" + cs.step_solid_count + "体)", `<span class="${cs.passed ? "badge-pass" : "badge-fail"}">${cs.interference_volume_mm3.toFixed(4)} mm³</span>`]);
  }
  if (v.thermal_pad_gaps && v.thermal_pad_gaps.interfaces && v.thermal_pad_gaps.interfaces.length) {
    for (const ti of v.thermal_pad_gaps.interfaces) {
      rows.push([`导热垫间隙 ${ti.target_id}`, `<span class="${ti.passed ? "badge-pass" : "badge-fail"}">${ti.measured_gap_mm?.toFixed(3)} mm</span>`]);
    }
  }
  if (v.rf_keepout && v.rf_keepout.applicable && v.rf_keepout.zones && v.rf_keepout.zones.length) {
    rows.push(["RF 窗口避让", v.rf_keepout.passed ? '<span class="badge-pass">0.000 mm³ 遮挡</span>' : '<span class="badge-fail">BLOCKED</span>']);
  }
  if (v.dfa_insertion) {
    const dfa = v.dfa_insertion;
    const modes = (dfa.shells || []).map(s => `${s.insertion_mode}${s.tilt_deg ? " " + s.tilt_deg + "°" : ""}`);
    const uniqModes = [...new Set(modes)].join(" / ");
    rows.push(["DFA 装机路径校验", `<span class="${dfa.passed ? "badge-pass" : "badge-fail"}">${dfa.passed ? "PASS" : "BLOCKED"} (${uniqModes})</span>`]);
  }
  if (v.cable_overmold_audit && v.cable_overmold_audit.ports_audited > 0) {
    const co = v.cable_overmold_audit;
    rows.push(["线缆插头握柄审计", `${co.clear_count} clear · ${co.slim_boot_advisory_count} slim · ${co.blocked_count} adv`]);
  }
  if (Array.isArray(m.led_light_pipes) && m.led_light_pipes.length) {
    rows.push(["LED 透明导光柱", `<span class="badge-pass">${m.led_light_pipes.length}× PC/PMMA 零干涉</span>`]);
  }
  if (v.hardware_parts_present && v.hardware_parts_present.applicable) {
    const hw = v.hardware_parts_present;
    const hc = hw.counts || {};
    const partsTxt = [];
    if (hc.fasteners_total) partsTxt.push(`${hc.fasteners_total}×螺丝`);
    if (hc.heat_set_inserts) partsTxt.push(`${hc.heat_set_inserts}×铜螺母`);
    if (hc.pem_standoffs) partsTxt.push(`${hc.pem_standoffs}×PEM柱`);
    if (hc.thermal_pads) partsTxt.push(`${hc.thermal_pads}×导热垫`);
    if (hc.rubber_feet) partsTxt.push(`${hc.rubber_feet}×脚垫`);
    if (hc.led_light_pipes) partsTxt.push(`${hc.led_light_pipes}×导光柱`);
    rows.push([
      "机械紧固件与辅料",
      `<span class="${hw.passed ? "badge-pass" : "badge-fail"}">${hw.passed ? "PASS" : "MISSING"} (${partsTxt.join(" · ") || hw.total_hardware_solids + " 件"})</span>`,
    ]);
  }
  if (m.mechanical_bom && m.mechanical_bom.total_parts_count) {
    const bs = m.mechanical_bom;
    rows.push(["整机结构 BOM", `${bs.total_parts_count} 件 (${bs.line_items} 类 · ${bs.total_mass_g} g)`]);
  }
  if (m.k_factor !== undefined) {
    rows.push(["K-Factor / BA(90°)", `${m.k_factor} / ${m.bend_allowance_90_mm} mm`]);
  }
  if (Array.isArray(m.machining_setups) && m.machining_setups.length) {
    rows.push(["CNC 加工工位", m.machining_setups.map(s => s.toUpperCase()).join(" / ")]);
  }
  if (m.outer_chamfer_enabled) {
    rows.push(["侧铣口高光倒角", `${m.outer_chamfer_mm} mm × 45°`]);
  }
  document.getElementById("verifyMetrics").innerHTML = rows.map(([k, val]) => `<div class="k">${k}</div><div class="v">${val}</div>`).join("");

  const dfmEl = document.getElementById("dfmList");
  const parts = d.parts || {};
  const chunks = [];
  for (const [pname, prep] of Object.entries(parts)) {
    chunks.push(`<div style="font-weight:700;color:#cbd5e1;margin-top:4px">${pname} (${prep.passed ? "PASS" : "FAIL"})</div>`);
    for (const chk of (prep.checks || [])) {
      chunks.push(`<div class="check-item ${chk.passed ? "ok" : "bad"}"><b>${chk.rule_id}</b> ${chk.name}<br/><span style="color:#94a3b8">${chk.message}</span></div>`);
    }
  }
  dfmEl.innerHTML = chunks.join("");
}

// --- Bind Controls ---
const $ = id => document.getElementById(id);
$("chkShowShell").onchange = e => { state.showShell = e.target.checked; requestDraw(); };
function setShowHardware(flag) {
  state.showHardware = !!flag;
  $("chkShowHardware").checked = state.showHardware;
  requestDraw();
}
$("chkShowHardware").onchange = e => setShowHardware(e.target.checked);
$("chkShowPcb").onchange = e => { state.showPcb = e.target.checked; requestDraw(); };
function setShowLabels(flag) {
  state.showLabels = !!flag;
  $("chkShowLabels").checked = state.showLabels;
  if (!state.showLabels) {
    labelOverlayEl.style.display = "none";
  }
  requestDraw();
}
$("chkShowLabels").onchange = e => setShowLabels(e.target.checked);

function setOpacityPct(pct) {
  state.opacity = pct / 100.0;
  $("rngOpacity").value = pct;
  $("valOpacity").textContent = pct + "%";
  $("btnOpaque").classList.toggle("on", pct === 100);
  $("btnXray").classList.toggle("on", pct === 35);
  $("btnGhost").classList.toggle("on", pct === 18);
  requestDraw();
}
$("rngOpacity").oninput = e => setOpacityPct(+e.target.value);
$("btnOpaque").onclick = () => setOpacityPct(100);
$("btnXray").onclick = () => setOpacityPct(35);
$("btnGhost").onclick = () => setOpacityPct(18);

function setExplodePct(pct) {
  state.explode = pct / 100.0;
  $("rngExplode").value = pct;
  $("valExplode").textContent = pct + "%";
  $("btnAssembled").classList.toggle("on", pct === 0);
  $("btnExplodeHalf").classList.toggle("on", pct === 55);
  $("btnExplodeFull").classList.toggle("on", pct === 100);
  requestDraw();
}
$("rngExplode").oninput = e => setExplodePct(+e.target.value);
$("btnAssembled").onclick = () => setExplodePct(0);
$("btnExplodeHalf").onclick = () => setExplodePct(55);
$("btnExplodeFull").onclick = () => setExplodePct(100);

function syncClipUI() {
  $("chkClipX").checked = state.clipXOn; $("rngClipX").value = state.clipXVal; $("valClipX").textContent = state.clipXVal.toFixed(1) + " mm";
  $("chkClipY").checked = state.clipYOn; $("rngClipY").value = state.clipYVal; $("valClipY").textContent = state.clipYVal.toFixed(1) + " mm";
  $("chkClipZ").checked = state.clipZOn; $("rngClipZ").value = state.clipZVal; $("valClipZ").textContent = state.clipZVal.toFixed(1) + " mm";
  requestDraw();
}
$("chkClipX").onchange = e => { state.clipXOn = e.target.checked; syncClipUI(); };
$("rngClipX").oninput = e => { state.clipXVal = +e.target.value; state.clipXOn = true; syncClipUI(); };
$("chkClipY").onchange = e => { state.clipYOn = e.target.checked; syncClipUI(); };
$("rngClipY").oninput = e => { state.clipYVal = +e.target.value; state.clipYOn = true; syncClipUI(); };
$("chkClipZ").onchange = e => { state.clipZOn = e.target.checked; syncClipUI(); };
$("rngClipZ").oninput = e => { state.clipZVal = +e.target.value; state.clipZOn = true; syncClipUI(); };
$("btnSliceSoc").onclick = () => {
  state.clipXOn = false;
  state.clipYOn = true; state.clipYVal = 31.0; // slices directly across U_SOC & U_DRAM centerline!
  state.clipZOn = false;
  state.yaw = 1.57; state.pitch = 0.22; state.dist = 135.0; // view directly into cut plane from +Y side
  syncClipUI();
};
$("btnClearClip").onclick = () => {
  state.clipXOn = false; state.clipYOn = false; state.clipZOn = false;
  syncClipUI();
};

const VIEW_PRESETS = {
  iso:    { yaw: -0.78, pitch: 0.52, dist: 155 },
  top:    { yaw: -1.57, pitch: 1.50, dist: 150 },
  east:   { yaw: 0.0,   pitch: 0.14, dist: 135 },
  south:  { yaw: -1.57, pitch: 0.14, dist: 145 },
  west:   { yaw: 3.14,  pitch: 0.16, dist: 135 },
  bottom: { yaw: -0.78, pitch: -0.70, dist: 155 },
};
for (const btn of document.querySelectorAll(".cam-btn[data-view]")) {
  btn.onclick = () => {
    const p = VIEW_PRESETS[btn.dataset.view];
    state.yaw = p.yaw; state.pitch = p.pitch; state.dist = p.dist;
    state.target = [SCENE.board_mm[0] * 0.5, SCENE.board_mm[1] * 0.5, 6.0];
    for (const x of document.querySelectorAll(".cam-btn[data-view]")) x.classList.toggle("active", x === btn);
    requestDraw();
  };
}
$("btnReset").onclick = () => {
  setOpacityPct(100);
  setExplodePct(0);
  state.clipXOn = state.clipYOn = state.clipZOn = false;
  syncClipUI();
  document.querySelector('.cam-btn[data-view="iso"]').click();
};

// --- Orbit / Pan / Zoom Pointer Controls ---
let drag = null;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => {
  drag = {
    x: e.clientX, y: e.clientY,
    yaw: state.yaw, pitch: state.pitch,
    target: [...state.target],
    pan: (e.button === 2 || e.shiftKey),
  };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", e => {
  if (!drag) return;
  const dx = e.clientX - drag.x;
  const dy = e.clientY - drag.y;
  if (drag.pan) {
    const scale = state.dist * 0.0016;
    const rx = -Math.sin(state.yaw), ry = Math.cos(state.yaw);
    state.target[0] = drag.target[0] - dx * rx * scale;
    state.target[1] = drag.target[1] - dx * ry * scale;
    state.target[2] = drag.target[2] + dy * scale;
  } else {
    state.yaw = drag.yaw - dx * 0.0075;
    state.pitch = Math.max(-1.52, Math.min(1.52, drag.pitch + dy * 0.0075));
  }
  requestDraw();
});
canvas.addEventListener("pointerup", () => { drag = null; });
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  state.dist = Math.max(35, Math.min(420, state.dist * Math.exp(e.deltaY * 0.001)));
  requestDraw();
}, { passive: false });

// --- Expose deterministic state hook for automated inspection ---
window.__AI_MCAD_VIEWER__ = {
  selectProcess,
  setOpacityPct,
  setExplodePct,
  setShowHardware,
  setShowLabels,
  getPortLabels: () => PORT_LABELS.map(p => ({ ...p })),
  setClip(xOn, xVal, yOn, yVal, zOn, zVal) {
    state.clipXOn = !!xOn; if (xVal !== undefined) state.clipXVal = xVal;
    state.clipYOn = !!yOn; if (yVal !== undefined) state.clipYVal = yVal;
    state.clipZOn = !!zOn; if (zVal !== undefined) state.clipZVal = zVal;
    syncClipUI();
  },
  setCamera(yaw, pitch, dist) {
    state.yaw = yaw; state.pitch = pitch; if (dist) state.dist = dist;
    requestDraw();
  },
  getState: () => ({ ...state, processes: SCENE.process_order }),
};

// --- Render Loop ---
function drawMesh(m, alpha, explodeScale) {
  const model = mat4Translate(0, 0, m.explodeZ * explodeScale);
  gl.uniformMatrix4fv(loc.uModel, false, model);
  gl.uniform3fv(loc.uBaseColor, m.color);
  gl.uniform3fv(loc.uEmissive, m.emissive || [0, 0, 0]);
  gl.uniform1f(loc.uMetalness, m.metalness);
  gl.uniform1f(loc.uRoughness, m.roughness);
  gl.uniform1f(loc.uAlpha, alpha);

  gl.bindBuffer(gl.ARRAY_BUFFER, m.posBuf);
  gl.enableVertexAttribArray(loc.aPos);
  gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);

  gl.bindBuffer(gl.ARRAY_BUFFER, m.nrmBuf);
  gl.enableVertexAttribArray(loc.aNrm);
  gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);

  gl.drawArrays(gl.TRIANGLES, 0, m.count);
}

function render() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    needsDraw = true;
  }
  if (needsDraw) {
    needsDraw = false;
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.055, 0.082, 0.133, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE); // double-sided so cutaway sections render interior walls!

    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const camPos = [
      state.target[0] + state.dist * cp * cy,
      state.target[1] + state.dist * cp * sy,
      state.target[2] + state.dist * sp,
    ];
    const proj = mat4Perspective(40 * Math.PI / 180, w / h, 1.0, 1200.0);
    const view = mat4LookAt(camPos, state.target, [0, 0, 1]);
    const vp = mat4Mul(proj, view);

    gl.uniformMatrix4fv(loc.uViewProj, false, vp);
    gl.uniform3fv(loc.uCamPos, camPos);
    gl.uniform3f(loc.uClipEnabled, state.clipXOn ? 1 : 0, state.clipYOn ? 1 : 0, state.clipZOn ? 1 : 0);
    gl.uniform3f(loc.uClipVals, state.clipXVal, state.clipYVal, state.clipZVal);

    // 1. Studio floor reference grid
    gl.uniform1f(loc.uIsGrid, 1.0);
    gl.uniformMatrix4fv(loc.uModel, false, mat4Identity());
    gl.uniform3f(loc.uBaseColor, 0.18, 0.26, 0.38);
    gl.uniform1f(loc.uAlpha, 0.45);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindBuffer(gl.ARRAY_BUFFER, gridGeo.posBuf);
    gl.enableVertexAttribArray(loc.aPos);
    gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, gridGeo.nrmBuf);
    gl.enableVertexAttribArray(loc.aNrm);
    gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, gridGeo.count);
    gl.uniform1f(loc.uIsGrid, 0.0);

    // 2. Opaque pass: PCB components, opaque hardware (fasteners/inserts/standoffs/feet), and solid shells
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    if (state.showPcb) {
      for (const m of pcbGpuMeshes) drawMesh(m, 1.0, state.explode);
    }
    const activeParts = procGpuMeshes[state.activeProc] || [];
    const shellOpaque = activeParts.filter(m => !m.isHardware && !m.isOptical);
    const shellOptical = activeParts.filter(m => !m.isHardware && m.isOptical);
    const hwOpaque = activeParts.filter(m => m.isHardware && !m.isOptical);
    const hwOptical = activeParts.filter(m => m.isHardware && m.isOptical);

    if (state.showHardware) {
      for (const m of hwOpaque) drawMesh(m, 1.0, state.explode);
    }
    if (state.showShell && state.opacity >= 0.99) {
      for (const m of shellOpaque) drawMesh(m, 1.0, state.explode);
    }

    // 3. Transparent pass: X-ray translucent shells + translucent optical light pipes & silicone thermal pads
    const hasShellTrans = state.showShell && (state.opacity < 0.99 || shellOptical.length > 0);
    const hasHwTrans = state.showHardware && hwOptical.length > 0;
    if (hasShellTrans || hasHwTrans) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      if (state.showShell && state.opacity < 0.99) {
        for (const m of shellOpaque) drawMesh(m, state.opacity, state.explode);
      }
      if (state.showShell) {
        for (const m of shellOptical) drawMesh(m, Math.min(m.alpha, Math.max(0.28, state.opacity)), state.explode);
      }
      if (state.showHardware) {
        for (const m of hwOptical) drawMesh(m, m.alpha, state.explode);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    // 4. Sync 3D port callout overlay with exact frame view-projection matrix
    updatePortLabels(vp, camPos);
  }
  requestAnimationFrame(render);
}

window.addEventListener("resize", requestDraw);
updateInfoPanels();
requestAnimationFrame(render);
</script>
</body>
</html>
"""
