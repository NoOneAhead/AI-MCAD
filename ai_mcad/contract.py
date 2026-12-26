"""Universal PCB Mechanical Contract Extractor for AI-EDA design.json files.

Extracts board outline, nominal stackup thickness, mounting holes (NPTH),
real 3D component envelopes, directional port interfaces, height limits,
thermal targets, and RF keepout windows into a deterministic SHA256-sealed
``mechanical_contract.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

CONTRACT_SCHEMA = "ai-mcad/mechanical-contract/1.0"
VALID_ACTUATION_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")
_LOCAL_AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}

# Semantic classification tokens (vendor/board agnostic)
_TOP_ENTRY_TOKENS = (
    "GPIO",
    "MIPI",
    "CSI",
    "DSI",
    "JST_SH",
    "JST-SH",
    "FAN",
    "UART",
    "SWD",
    "JTAG",
    "PINHDR",
    "HEADER",
    "SHROUDED",
    "POE",
    "RTC_BAT",
    "TSW",
)
_EDGE_CONNECTOR_TOKENS = (
    "RJ45",
    "ETH",
    "USB",
    "HDMI",
    "MICROSD",
    "SD_CARD",
    "SDCARD",
    "PCIE",
    "FPC",
    "JACK",
    "BARREL",
    "DC_IN",
    "SMA",
    "COAX",
    "DB9",
    "SFP",
    "DISPLAYPORT",
    "VGA",
    "RS485",
    "TERM_BLK",
    "TERMINAL",
)
_BUTTON_TOKENS = ("TACT", "BTN", "BUTTON", "SW_", "SWITCH", "KEY", "B3U")
_LED_TOKENS = ("LED", "D_PWR", "D_ACT", "D_STAT", "D_USR", "INDICATOR")
_PRIMARY_THERMAL_TOKENS = (
    "SOC",
    "CPU",
    "MPU",
    "MCU",
    "STM32",
    "APU",
    "GPU",
    "FPGA",
    "ASIC",
    "DRAM",
    "LPDDR",
    "DDR",
    "SDRAM",
    "BCM27",
    "RK35",
    "IHS",
)
_SECONDARY_THERMAL_TOKENS = (
    "PMIC",
    "BUCK",
    "TPS62",
    "TPS54",
    "MP23",
    "PHY",
    "DP838",
    "HUB",
    "USB25",
    "MOSFET",
    "LDO",
)
_RF_TOKENS = (
    "RF_SHIELD",
    "WIFI",
    "WLAN",
    "CYW43",
    "ESP32",
    "ESP82",
    "NRF5",
    "BLE",
    "BLUETOOTH",
    "LORA",
    "SX12",
    "GNSS",
    "GPS",
    "ANTENNA",
    "RF_CAN",
    "U_RF",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_contract_sha256(contract: dict[str, Any]) -> str:
    payload = {k: v for k, v in contract.items() if k != "contract_sha256"}
    return _sha256_bytes(canonical_json_bytes(payload))


def verify_contract_sha256(contract: dict[str, Any]) -> bool:
    expected = contract.get("contract_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    return compute_contract_sha256(contract) == expected


def _round4(v: float) -> float:
    return round(float(v), 4)


def _extract_board_thickness_mm(design: dict[str, Any]) -> tuple[float, str]:
    laminate = design.get("laminate")
    if isinstance(laminate, dict) and isinstance(laminate.get("nominal_board_um"), (int, float)):
        return _round4(laminate["nominal_board_um"] / 1000.0), "laminate.nominal_board_um"
    board = design.get("board", {})
    copper = board.get("copper") or []
    dielectric = board.get("dielectric") or []
    if copper or dielectric:
        total_um = sum(float(x) for x in copper) + sum(float(x) for x in dielectric)
        if total_um > 0:
            return _round4(total_um / 1000.0), "sum(copper)+sum(dielectric)"
    return 1.6, "default_1.6mm"


def _extract_mounting_holes(board: dict[str, Any]) -> list[dict[str, Any]]:
    holes: list[dict[str, Any]] = []
    raw_npth = board.get("npth") or []
    for idx, item in enumerate(raw_npth):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            pos, dia = item
            x_mm = _round4(float(pos[0]) / 1000.0)
            y_mm = _round4(float(pos[1]) / 1000.0)
            dia_mm = _round4(float(dia) / 1000.0)
        elif isinstance(item, dict):
            at = item.get("at") or [item.get("x_um", 0.0), item.get("y_um", 0.0)]
            x_mm = _round4(float(at[0]) / 1000.0)
            y_mm = _round4(float(at[1]) / 1000.0)
            dia_mm = _round4(float(item.get("diameter_um", item.get("dia_um", 2750.0))) / 1000.0)
        else:
            continue
        holes.append(
            {
                "id": f"MH{idx + 1}",
                "x_mm": x_mm,
                "y_mm": y_mm,
                "diameter_mm": dia_mm,
                "plated": False,
            }
        )
    return holes


def _part_bbox_mm(part: dict[str, Any], board_thickness_mm: float) -> dict[str, float]:
    cx = float(part["at"][0]) / 1000.0
    cy = float(part["at"][1]) / 1000.0
    pkg = part.get("package") or {}
    body = pkg.get("body") or [1000.0, 1000.0]
    bw = float(body[0]) / 1000.0
    bh = float(body[1]) / 1000.0
    rot_deg = float(part.get("rot", 0.0)) % 360.0

    # Exact bounding box of rotated rectangle
    if abs(rot_deg % 180.0) < 1e-6:
        dx, dy = bw, bh
    elif abs((rot_deg % 180.0) - 90.0) < 1e-6:
        dx, dy = bh, bw
    else:
        rad = math.radians(rot_deg)
        c, s = abs(math.cos(rad)), abs(math.sin(rad))
        dx = bw * c + bh * s
        dy = bw * s + bh * c

    h_um = pkg.get("height")
    h_mm = float(h_um) / 1000.0 if isinstance(h_um, (int, float)) and h_um > 0 else 1.0
    is_bottom = bool(part.get("bottom", False))
    if is_bottom:
        zmin, zmax = -h_mm, 0.0
    else:
        zmin, zmax = board_thickness_mm, board_thickness_mm + h_mm

    return {
        "xmin": _round4(cx - dx / 2.0),
        "xmax": _round4(cx + dx / 2.0),
        "ymin": _round4(cy - dy / 2.0),
        "ymax": _round4(cy + dy / 2.0),
        "zmin": _round4(zmin),
        "zmax": _round4(zmax),
        "cx": _round4(cx),
        "cy": _round4(cy),
        "dx": _round4(dx),
        "dy": _round4(dy),
        "dz": _round4(h_mm),
    }


def _tokens_match(text: str, tokens: tuple[str, ...]) -> bool:
    u = text.upper()
    return any(tok in u for tok in tokens)


def transform_actuation_axis(axis: str, rot_deg: float = 0.0, bottom: bool = False) -> str:
    """Transform a component-local actuation axis into board-level world direction.

    Follows the exact AI-EDA placement coordinate convention:
    1. When ``bottom=True``, mirror across the local Y axis (``side = -1`` flips local ``u`` and ``z``).
    2. Rotate counter-clockwise around ``+Z`` by ``rot_deg`` degrees.
    3. Map the resulting unit vector to ``east | west | north | south | top | bottom``.
    """
    if not isinstance(axis, str) or axis not in _LOCAL_AXIS_VECTORS:
        raise ValueError(
            f"Invalid actuation_axis {axis!r}; expected one of {VALID_ACTUATION_AXES}"
        )
    u, v, w = _LOCAL_AXIS_VECTORS[axis]
    side = -1.0 if bottom else 1.0
    u1 = side * u
    v1 = v
    w1 = side * w

    rad = math.radians(float(rot_deg) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    wx = u1 * c - v1 * s
    wy = u1 * s + v1 * c
    wz = w1

    ax, ay, az = abs(wx), abs(wy), abs(wz)
    if az >= ax and az >= ay:
        return "top" if wz >= 0.0 else "bottom"
    if ax >= ay:
        return "east" if wx >= 0.0 else "west"
    return "north" if wy >= 0.0 else "south"


def _has_right_angle_marker(kind: str, mpn: str) -> bool:
    tokens = set(re.split(r"[^A-Z0-9]+", f"{kind} {mpn}".upper()))
    return (
        "RA" in tokens
        or "SIDE" in tokens
        or "RIGHTANGLE" in tokens
        or ("RIGHT" in tokens and "ANGLE" in tokens)
        or bool(re.match(r"^S\d+B-(XH|PH|SH|GH|EH|VH|ZH)\b", mpn.strip().upper()))
    )


def _has_right_angle_button_marker(kind: str, mpn: str) -> bool:
    return _has_right_angle_marker(kind, mpn)


def _is_screw_terminal_block(pid: str, mpn: str, kind: str) -> bool:
    combined = f"{pid} {mpn} {kind}".upper()
    if re.search(r"PHOENIX[_-]?PT|SCREW[_-]?TERM|TERMINAL[_-]?BLOCK|TERM[_-]?BLK", combined):
        return True
    if re.match(r"^(19846|18436)\d{2}\b", mpn.strip()):
        return True
    return False


def resolve_connector_mating_orientation(
    part: dict[str, Any],
    nearest_dist: float,
) -> str:
    """Resolve connector mating axis orientation: ``'right_angle'`` (side entry) or ``'vertical'`` (top/bottom).

    Board- and refdes-agnostic:
    - Right-angle markers (``RA``, ``RIGHT_ANGLE``, ``SIDE``, JST ``S*B-XH``), screw terminal blocks
      (``PHOENIX_PT``, ``19846xx``), shielded side I/O (USB/HDMI/RJ45/Ethernet), card slots, and
      PCIe FPC connectors resolve to ``'right_angle'``.
    - Vertical shrouded headers (JST ``B*B-XH`` / ``JST_XH`` without ``RA``/``SIDE``), pin headers
      (``TSW``, ``RPI_GPIO``, ``SWD``, ``JTAG``), and vertical MIPI FPCs always resolve to
      ``'vertical'`` regardless of proximity to a board edge.
    """
    pid = str(part.get("id", ""))
    mpn = str(part.get("mpn", ""))
    pkg = part.get("package") or {}
    kind = str(pkg.get("kind", ""))
    src = pkg.get("source") or {}
    combined = f"{pid} {mpn} {kind}"
    mpn_u = mpn.strip().upper()

    if _has_right_angle_marker(kind, mpn):
        return "right_angle"

    if _is_screw_terminal_block(pid, mpn, kind):
        return "right_angle"

    # Explicit vertical JST shrouded headers (B*B-XH/PH/SH/...) or JST_* without RA/SIDE marker
    if re.match(r"^B\d+B-(XH|PH|SH|GH|EH|VH|ZH)\b", mpn_u):
        return "vertical"
    if re.search(r"JST[_-]?(XH|PH|SH|GH|EH|VH|ZH)", combined, re.IGNORECASE):
        return "vertical"

    if src.get("connector_style") == "shielded_io" or _tokens_match(
        combined,
        (
            "RJ45",
            "ETH",
            "USB",
            "HDMI",
            "MICROSD",
            "SD_CARD",
            "SDCARD",
            "PCIE",
            "JACK",
            "BARREL",
            "DC_IN",
            "SMA",
            "COAX",
            "DB9",
            "SFP",
            "DISPLAYPORT",
            "VGA",
        ),
    ):
        return "right_angle"

    if _tokens_match(combined, _TOP_ENTRY_TOKENS) or re.search(r"RPI[_-]?GPIO", combined, re.IGNORECASE):
        return "vertical"

    if bool(src.get("connector", False)) and nearest_dist <= 4.0:
        return "right_angle"

    return "vertical"


def extract_tool_access(
    part: dict[str, Any],
    direction: str,
    bbox: dict[str, float],
    board_w: float,
    board_h: float,
) -> tuple[str | None, dict[str, float] | None]:
    """Extract secondary top screwdriver tool-access envelope for side-entry screw terminal blocks."""
    if direction not in ("east", "west", "north", "south") or bool(part.get("bottom", False)):
        return None, None
    pid = str(part.get("id", ""))
    mpn = str(part.get("mpn", ""))
    pkg = part.get("package") or {}
    kind = str(pkg.get("kind", ""))
    if not _is_screw_terminal_block(pid, mpn, kind):
        return None, None

    z_top = _round4(float(bbox["zmax"]))
    half_depth = 2.10  # 4.20 mm window depth accommodates Ø3.5 mm screwdriver shaft cleanly
    end_inset = 0.80

    if direction in ("west", "east"):
        y0 = float(bbox["ymin"]) + end_inset
        y1 = float(bbox["ymax"]) - end_inset
        if y1 - y0 < 3.0:
            y0, y1 = float(bbox["ymin"]), float(bbox["ymax"])
        cx = float(bbox["cx"])
        x0 = max(0.10, cx - half_depth)
        x1 = min(board_w - 0.10, x0 + 2.0 * half_depth)
        x0 = max(0.10, x1 - 2.0 * half_depth)
        return "top", {
            "xmin": _round4(x0),
            "xmax": _round4(x1),
            "ymin": _round4(y0),
            "ymax": _round4(y1),
            "zmin": z_top,
            "zmax": z_top,
        }

    x0 = float(bbox["xmin"]) + end_inset
    x1 = float(bbox["xmax"]) - end_inset
    if x1 - x0 < 3.0:
        x0, x1 = float(bbox["xmin"]), float(bbox["xmax"])
    cy = float(bbox["cy"])
    y0 = max(0.10, cy - half_depth)
    y1 = min(board_h - 0.10, y0 + 2.0 * half_depth)
    y0 = max(0.10, y1 - 2.0 * half_depth)
    return "top", {
        "xmin": _round4(x0),
        "xmax": _round4(x1),
        "ymin": _round4(y0),
        "ymax": _round4(y1),
        "zmin": z_top,
        "zmax": z_top,
    }


def resolve_button_actuation(
    part: dict[str, Any],
    nearest_edge: str,
    nearest_dist: float,
) -> tuple[str | None, str]:
    """Resolve ``(actuation_axis_local, actuation_direction)`` for a button component.

    Uses explicit ``package.source.actuation_axis`` when provided. For legacy ``design.json``
    inputs without ``actuation_axis``, only infers side actuation from ``nearest_edge`` when
    ``package.kind`` / ``mpn`` explicitly denotes a right-angle / side-actuated switch and
    ``nearest_dist <= 5.0`` mm; standard vertical tactile switches always default to
    ``"bottom" if bottom else "top"``.
    """
    pkg = part.get("package") or {}
    src = pkg.get("source") or {}
    is_bottom = bool(part.get("bottom", False))
    rot_deg = float(part.get("rot", 0.0))

    raw_axis = src.get("actuation_axis")
    if raw_axis is not None:
        return raw_axis, transform_actuation_axis(raw_axis, rot_deg=rot_deg, bottom=is_bottom)

    kind = str(pkg.get("kind", ""))
    mpn = str(part.get("mpn", ""))
    if _has_right_angle_button_marker(kind, mpn) and nearest_dist <= 5.0:
        return None, nearest_edge

    return None, ("bottom" if is_bottom else "top")


def _classify_part(
    part: dict[str, Any],
    bbox: dict[str, float],
    board_w: float,
    board_h: float,
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """Return (port_category, access_direction, special_role, actuation_axis_local, mating_orientation).

    port_category: 'shielded_io' | 'ribbon_fpc' | 'card_slot' | 'header' | 'button' | 'led' | None
    access_direction: 'east' | 'west' | 'north' | 'south' | 'top' | 'bottom' | None
    special_role: 'thermal_primary' | 'thermal_secondary' | 'rf_keepout' | None
    actuation_axis_local: declared local actuation_axis for buttons, else None
    mating_orientation: 'right_angle' | 'vertical' for connectors, else None
    """
    pid = str(part.get("id", ""))
    mpn = str(part.get("mpn", ""))
    pkg = part.get("package") or {}
    kind = str(pkg.get("kind", ""))
    src = pkg.get("source") or {}
    is_bottom = bool(part.get("bottom", False))
    combined = f"{pid} {mpn} {kind}"

    pid_u = pid.upper()
    leaf = pid_u.rsplit("_", 1)[-1]
    is_passive = (
        pid_u.startswith(("C_", "R_", "L_", "FB_", "RN_", "TP_"))
        or (len(leaf) >= 2 and leaf[0] in ("C", "R", "L") and leaf[1].isdigit())
        or kind.upper().startswith(("C0", "C1", "R0", "R1", "IND"))
    )
    is_ic = (
        pid_u.startswith(("U_", "IC"))
        or (len(leaf) >= 2 and leaf[0] == "U" and leaf[1].isdigit())
    )

    # Special thermal / RF roles
    special_role: str | None = None
    if not is_passive and _tokens_match(combined, _RF_TOKENS):
        special_role = "rf_keepout"
    elif not is_passive and _tokens_match(combined, _PRIMARY_THERMAL_TOKENS) and (bbox["dx"] * bbox["dy"] >= 35.0):
        special_role = "thermal_primary"
    elif is_ic and _tokens_match(combined, _SECONDARY_THERMAL_TOKENS):
        special_role = "thermal_secondary"

    # Edge distances
    edge_dists = {
        "west": bbox["xmin"],
        "east": board_w - bbox["xmax"],
        "south": bbox["ymin"],
        "north": board_h - bbox["ymax"],
    }
    nearest_edge, nearest_dist = min(edge_dists.items(), key=lambda kv: kv[1])

    # Determine if this part is an external / user-accessible interface
    is_connector_flag = bool(src.get("connector", False))
    is_ref_conn = (
        pid_u.startswith(("J_", "P_", "CON", "CN", "X_", "HDR"))
        or (len(leaf) >= 2 and leaf[0] in ("J", "P") and leaf[1].isdigit())
    )
    is_btn = not is_passive and not is_ic and (
        _tokens_match(combined, _BUTTON_TOKENS)
        or (len(leaf) >= 2 and leaf[0] == "S" and leaf[1].isdigit())
    )
    is_led = not is_passive and not is_ic and _tokens_match(combined, _LED_TOKENS)

    if is_btn:
        act_axis_local, act_direction = resolve_button_actuation(part, nearest_edge, nearest_dist)
        return "button", act_direction, special_role, act_axis_local, None

    if is_led:
        direction = nearest_edge if nearest_dist <= 5.0 else ("bottom" if is_bottom else "top")
        return "led", direction, special_role, None, None

    if is_connector_flag or is_ref_conn or (not is_ic and not is_passive and _tokens_match(combined, _EDGE_CONNECTOR_TOKENS)):
        mating_orient = resolve_connector_mating_orientation(part, nearest_dist)

        if _tokens_match(combined, ("MICROSD", "SD_CARD", "SDCARD")):
            direction = nearest_edge if nearest_dist <= 5.0 else ("bottom" if is_bottom else "top")
            return "card_slot", direction, special_role, None, "right_angle"

        if _tokens_match(combined, ("PCIE",)):
            direction = nearest_edge if nearest_dist <= 5.0 else "top"
            return "ribbon_fpc", direction, special_role, None, "right_angle"

        # Strictly honor vertical mating orientation regardless of edge proximity!
        if mating_orient == "vertical":
            cat = "ribbon_fpc" if _tokens_match(combined, ("FPC", "ZIF", "CSI", "DSI")) else "header"
            return cat, ("bottom" if is_bottom else "top"), special_role, None, "vertical"

        # Right-angle / side-entry connector
        if _is_screw_terminal_block(pid, mpn, kind):
            direction = nearest_edge if nearest_dist <= 6.0 else ("bottom" if is_bottom else "top")
            return "header", direction, special_role, None, "right_angle"

        if nearest_dist <= 5.0 or is_connector_flag:
            cat = (
                "shielded_io"
                if (is_connector_flag or _tokens_match(combined, ("USB", "HDMI", "RJ45", "ETH")) or _has_right_angle_marker(kind, mpn))
                else "header"
            )
            return cat, nearest_edge, special_role, None, "right_angle"

        return "header", ("bottom" if is_bottom else "top"), special_role, None, "vertical"

    return None, None, special_role, None, None


def extract_port_opening_profile(
    part: dict[str, Any],
    category: str,
    direction: str,
    bbox: dict[str, float],
    board_t: float,
) -> dict[str, Any] | None:
    """Extract the true metallic receptacle opening profile for side-mounted I/O and card-slot ports.

    Board- and refdes-agnostic: derives conformal geometry (``stadium`` for USB-C, ``trapezoid``
    for Micro-HDMI / standard HDMI, ``rect`` for RJ45 / USB-A / microSD / other side ports) from
    package semantics, footprint span, and stackup thickness.
    """
    if category not in ("shielded_io", "card_slot") or direction not in ("east", "west", "north", "south"):
        return None

    pid = str(part.get("id", ""))
    mpn = str(part.get("mpn", ""))
    pkg = part.get("package") or {}
    kind = str(pkg.get("kind", ""))
    combined = f"{pid} {mpn} {kind}"
    is_bottom = bool(part.get("bottom", False))

    if direction in ("east", "west"):
        s_lo_raw, s_hi_raw = float(bbox["ymin"]), float(bbox["ymax"])
    else:
        s_lo_raw, s_hi_raw = float(bbox["xmin"]), float(bbox["xmax"])
    span_w = s_hi_raw - s_lo_raw
    center_s = 0.5 * (s_lo_raw + s_hi_raw)
    dz = float(bbox["zmax"]) - float(bbox["zmin"])

    if re.search(r"USB.?C|USBC|USB4105|USB4110", combined, re.IGNORECASE):
        width_mm = _round4(min(span_w, 8.94))
        height_mm = _round4(min(max(2.85, dz - 0.16), 3.10))
        if is_bottom:
            z_max_mm = _round4(-0.16)
            z_min_mm = _round4(z_max_mm - height_mm)
        else:
            z_min_mm = _round4(board_t + 0.16)
            z_max_mm = _round4(z_min_mm + height_mm)
        corner_r = _round4(height_mm * 0.42)
        return {
            "shape": "stadium",
            "width_mm": width_mm,
            "height_mm": height_mm,
            "center_s_mm": _round4(center_s),
            "s_min_mm": _round4(center_s - width_mm / 2.0),
            "s_max_mm": _round4(center_s + width_mm / 2.0),
            "z_min_mm": z_min_mm,
            "z_max_mm": z_max_mm,
            "corner_radius_mm": corner_r,
        }

    if re.search(r"HDMI", combined, re.IGNORECASE):
        is_micro = bool(re.search(r"MICRO.?HDMI|HDMI.?D", combined, re.IGNORECASE)) or span_w < 10.0
        if is_micro:
            width_mm = _round4(min(span_w, 6.45))
            height_mm = _round4(max(2.70, min(dz, 3.05)))
            chamfer_mm = 0.85
        else:
            width_mm = _round4(min(span_w, 14.8))
            height_mm = _round4(max(5.2, min(dz, 5.8)))
            chamfer_mm = 1.80
        if is_bottom:
            z_max_mm = _round4(-0.14)
            z_min_mm = _round4(z_max_mm - height_mm)
        else:
            z_min_mm = _round4(board_t + 0.14)
            z_max_mm = _round4(z_min_mm + height_mm)
        return {
            "shape": "trapezoid",
            "width_mm": width_mm,
            "height_mm": height_mm,
            "center_s_mm": _round4(center_s),
            "s_min_mm": _round4(center_s - width_mm / 2.0),
            "s_max_mm": _round4(center_s + width_mm / 2.0),
            "z_min_mm": z_min_mm,
            "z_max_mm": z_max_mm,
            "chamfer_mm": chamfer_mm,
        }

    # Standard rectangular side receptacle (RJ45, USB-A, microSD, etc.)
    if not is_bottom and category == "shielded_io":
        z_min_mm = _round4(max(float(bbox["zmin"]), board_t + 0.05))
        z_max_mm = _round4(float(bbox["zmax"]))
    else:
        z_min_mm = _round4(float(bbox["zmin"]))
        z_max_mm = _round4(float(bbox["zmax"]))
    return {
        "shape": "rect",
        "width_mm": _round4(span_w),
        "height_mm": _round4(max(0.1, z_max_mm - z_min_mm)),
        "center_s_mm": _round4(center_s),
        "s_min_mm": _round4(s_lo_raw),
        "s_max_mm": _round4(s_hi_raw),
        "z_min_mm": z_min_mm,
        "z_max_mm": z_max_mm,
    }


def _default_port_clearance(category: str) -> float:
    return {
        "shielded_io": 0.8,
        "ribbon_fpc": 1.0,
        "card_slot": 1.0,
        "header": 1.0,
        "button": 0.5,
        "led": 0.5,
    }.get(category, 0.8)


def extract_mechanical_contract(
    design_path: str | Path,
    output_path: str | Path | None = None,
    companion_step_path: str | Path | None = None,
    companion_glb_path: str | Path | None = None,
    thermal_budget_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract a universal mechanical contract from an AI-EDA ``design.json``."""
    design_file = Path(design_path).resolve()
    raw_bytes = design_file.read_bytes()
    source_sha256 = _sha256_bytes(raw_bytes)
    design = json.loads(raw_bytes.decode("utf-8"))

    # Optional sibling thermal_power_budget.json ingestion with strict SHA256 lock
    budget_data: dict[str, Any] | None = None
    detected_budget_path: str | None = None
    detected_budget_sha256: str | None = None
    budget_primary: dict[str, dict[str, Any]] = {}
    budget_secondary: dict[str, dict[str, Any]] = {}

    if thermal_budget_path is not None:
        if str(thermal_budget_path).strip():
            bp = Path(thermal_budget_path).resolve()
            if not bp.exists():
                raise ValueError(f"Thermal power budget file not found: {bp}")
            raw_budget = bp.read_bytes()
            detected_budget_path = str(bp)
            detected_budget_sha256 = _sha256_bytes(raw_budget)
            budget_data = json.loads(raw_budget.decode("utf-8"))
    else:
        sibling_bp = design_file.parent / "thermal_power_budget.json"
        if sibling_bp.is_file():
            raw_budget = sibling_bp.read_bytes()
            detected_budget_path = str(sibling_bp.resolve())
            detected_budget_sha256 = _sha256_bytes(raw_budget)
            budget_data = json.loads(raw_budget.decode("utf-8"))

    if budget_data is not None:
        b_sha = str(budget_data.get("source_design_sha256") or "")
        if b_sha != source_sha256:
            raise ValueError(
                f"Thermal power budget SHA256 mismatch: budget expects {b_sha[:12]}..., "
                f"design.json is {source_sha256[:12]}..."
            )
        for src_entry in budget_data.get("primary_thermal_sources") or []:
            ref = str(src_entry.get("ref") or "")
            if ref:
                budget_primary[ref] = src_entry
        for src_entry in budget_data.get("secondary_thermal_sources") or []:
            ref = str(src_entry.get("ref") or "")
            if ref:
                budget_secondary[ref] = src_entry

    board = design.get("board")
    if not isinstance(board, dict):
        raise ValueError(f"Invalid AI-EDA design.json (missing 'board' object): {design_file}")

    size_um = board.get("size")
    if not (isinstance(size_um, list) and len(size_um) == 2):
        raise ValueError(f"Invalid board.size in {design_file}: {size_um!r}")

    board_w = _round4(float(size_um[0]) / 1000.0)
    board_h = _round4(float(size_um[1]) / 1000.0)
    board_t, thickness_source = _extract_board_thickness_mm(design)
    mounting_holes = _extract_mounting_holes(board)

    raw_parts = board.get("parts") or []
    components: list[dict[str, Any]] = []
    ports: list[dict[str, Any]] = []
    thermal_sources: list[dict[str, Any]] = []
    rf_keepouts: list[dict[str, Any]] = []

    max_top_mm = 0.0
    max_top_part = ""
    max_bottom_mm = 0.0
    max_bottom_part = ""
    interior_max_top_mm = 0.0
    interior_max_top_part = ""

    for pt in raw_parts:
        bbox = _part_bbox_mm(pt, board_t)
        is_bottom = bool(pt.get("bottom", False))
        pid = str(pt.get("id", ""))
        mpn = str(pt.get("mpn", ""))
        pkg = pt.get("package") or {}
        kind = str(pkg.get("kind", ""))

        port_cat, access_dir, special_role, act_axis_local, mating_orient = _classify_part(
            pt, bbox, board_w, board_h
        )

        comp_entry = {
            "id": pid,
            "mpn": mpn,
            "package_kind": kind,
            "side": "bottom" if is_bottom else "top",
            "rotation_deg": float(pt.get("rot", 0.0)),
            "bbox_mm": {k: bbox[k] for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")},
            "center_mm": [bbox["cx"], bbox["cy"], _round4((bbox["zmin"] + bbox["zmax"]) / 2.0)],
            "size_mm": [bbox["dx"], bbox["dy"], bbox["dz"]],
        }
        components.append(comp_entry)

        if is_bottom:
            if bbox["dz"] > max_bottom_mm:
                max_bottom_mm = bbox["dz"]
                max_bottom_part = pid
        else:
            if bbox["dz"] > max_top_mm:
                max_top_mm = bbox["dz"]
                max_top_part = pid
            # Interior component: at least 5 mm inside all four board edges
            if (
                bbox["xmin"] >= 5.0
                and bbox["xmax"] <= board_w - 5.0
                and bbox["ymin"] >= 5.0
                and bbox["ymax"] <= board_h - 5.0
            ):
                if bbox["dz"] > interior_max_top_mm:
                    interior_max_top_mm = bbox["dz"]
                    interior_max_top_part = pid

        if port_cat and access_dir:
            if access_dir in ("east", "west"):
                opening_wh = [bbox["dy"], bbox["dz"]]
            elif access_dir in ("north", "south"):
                opening_wh = [bbox["dx"], bbox["dz"]]
            else:
                opening_wh = [bbox["dx"], bbox["dy"]]

            port_entry: dict[str, Any] = {
                "id": pid,
                "mpn": mpn,
                "package_kind": kind,
                "category": port_cat,
                "side": "bottom" if is_bottom else "top",
                "direction": access_dir,
                "bbox_mm": comp_entry["bbox_mm"],
                "opening_size_mm": [_round4(opening_wh[0]), _round4(opening_wh[1])],
                "recommended_clearance_mm": _default_port_clearance(port_cat),
            }
            if port_cat == "button":
                port_entry["actuation_axis_local"] = act_axis_local
                port_entry["actuation_direction"] = access_dir
            if mating_orient is not None:
                port_entry["mating_orientation"] = mating_orient
            tool_dir, tool_bb = extract_tool_access(pt, access_dir, bbox, board_w, board_h)
            if tool_dir is not None and tool_bb is not None:
                port_entry["tool_access_direction"] = tool_dir
                port_entry["tool_access_bbox_mm"] = tool_bb
            opening_profile = extract_port_opening_profile(pt, port_cat, access_dir, comp_entry["bbox_mm"], board_t)
            if opening_profile is not None:
                port_entry["opening_profile"] = opening_profile
            ports.append(port_entry)

        # Thermal budget overrides/augments heuristic thermal classification when present
        budget_info: dict[str, Any] | None = None
        thermal_source_basis = "heuristic"
        if pid in budget_primary:
            special_role = "thermal_primary"
            budget_info = budget_primary[pid]
            thermal_source_basis = "thermal_power_budget"
        elif pid in budget_secondary and special_role != "rf_keepout":
            special_role = "thermal_secondary"
            budget_info = budget_secondary[pid]
            thermal_source_basis = "thermal_power_budget"

        if special_role in ("thermal_primary", "thermal_secondary"):
            # Inset contact zone by 0.5 mm inside package body to guarantee zero interference
            # with closely adjacent decoupling capacitors or headers.
            inset = min(0.5, bbox["dx"] * 0.1, bbox["dy"] * 0.1)
            pad_gap = float((budget_info or {}).get("recommended_pad_gap_mm", 0.5))
            t_entry: dict[str, Any] = {
                "id": pid,
                "mpn": mpn,
                "package_kind": kind,
                "priority": "primary" if special_role == "thermal_primary" else "secondary",
                "source": thermal_source_basis,
                "side": "bottom" if is_bottom else "top",
                "bbox_mm": comp_entry["bbox_mm"],
                "contact_zone_mm": {
                    "xmin": _round4(bbox["xmin"] + inset),
                    "xmax": _round4(bbox["xmax"] - inset),
                    "ymin": _round4(bbox["ymin"] + inset),
                    "ymax": _round4(bbox["ymax"] - inset),
                },
                "top_z_mm": bbox["zmax"] if not is_bottom else bbox["zmin"],
                "recommended_thermal_pad_gap_mm": _round4(pad_gap),
            }
            if budget_info is not None:
                if "tdp_nominal_w" in budget_info:
                    t_entry["tdp_nominal_w"] = float(budget_info["tdp_nominal_w"])
                if "estimated_loss_w" in budget_info:
                    t_entry["estimated_loss_w"] = float(budget_info["estimated_loss_w"])
                if "tj_max_c" in budget_info:
                    t_entry["tj_max_c"] = float(budget_info["tj_max_c"])
                if "recommended_pad_k_w_mk" in budget_info:
                    t_entry["recommended_pad_k_w_mk"] = float(budget_info["recommended_pad_k_w_mk"])
            thermal_sources.append(t_entry)

        if special_role == "rf_keepout":
            margin = 1.5
            rf_keepouts.append(
                {
                    "id": pid,
                    "mpn": mpn,
                    "package_kind": kind,
                    "side": "bottom" if is_bottom else "top",
                    "bbox_mm": comp_entry["bbox_mm"],
                    "recommended_margin_mm": margin,
                    "keepout_window_mm": {
                        "xmin": _round4(max(1.0, bbox["xmin"] - margin)),
                        "xmax": _round4(min(board_w - 1.0, bbox["xmax"] + margin)),
                        "ymin": _round4(max(1.0, bbox["ymin"] - margin)),
                        "ymax": _round4(min(board_h - 1.0, bbox["ymax"] + margin)),
                    },
                    "reason": "Prevent metallic enclosure Faraday attenuation above RF transceiver/antenna",
                }
            )

    # Sort lists deterministically for reproducible SHA256
    components.sort(key=lambda c: c["id"])
    ports.sort(key=lambda p: (p["direction"], p["id"]))
    thermal_sources.sort(
        key=lambda t: (
            0 if t["priority"] == "primary" else 1,
            -float(t.get("tdp_nominal_w", t.get("estimated_loss_w", 0.0))),
            t["id"],
        )
    )
    rf_keepouts.sort(key=lambda r: r["id"])

    # Auto-detect companion STEP & GLB files next to design.json if not explicitly supplied
    detected_step: str | None = None
    if companion_step_path is not None:
        sp = Path(companion_step_path).resolve()
        if sp.exists():
            detected_step = str(sp)
    else:
        mech_dir = design_file.parent / "mechanical"
        if mech_dir.is_dir():
            step_files = sorted(mech_dir.glob("*.step")) + sorted(mech_dir.glob("*.stp"))
            if step_files:
                detected_step = str(step_files[0].resolve())

    detected_glb: str | None = None
    if companion_glb_path is not None:
        gp = Path(companion_glb_path).resolve()
        if gp.exists():
            detected_glb = str(gp)
    else:
        mech_dir = design_file.parent / "mechanical"
        if mech_dir.is_dir():
            glb_files = sorted(mech_dir.glob("*.glb"))
            if glb_files:
                detected_glb = str(glb_files[0].resolve())

    ports_by_direction: dict[str, list[str]] = {}
    for p in ports:
        ports_by_direction.setdefault(p["direction"], []).append(p["id"])

    declared_max_h = board.get("max_height")
    declared_max_h_mm = (
        _round4(float(declared_max_h) / 1000.0)
        if isinstance(declared_max_h, (int, float)) and declared_max_h > 0
        else None
    )

    contract: dict[str, Any] = {
        "schema": CONTRACT_SCHEMA,
        "coordinate_system": {
            "units": "mm",
            "origin": "pcb_bottom_south_west_corner",
            "x_axis": "west_to_east",
            "y_axis": "south_to_north",
            "z_axis": "bottom_to_top (pcb_bottom=0.0, pcb_top=board.thickness_mm)",
        },
        "source": {
            "board_name": design_file.parent.name,
            "design_path": str(design_file),
            "design_sha256": source_sha256,
            "base_key": design.get("base_key"),
            "design_key": design.get("key"),
            "companion_step_path": detected_step,
            "companion_glb_path": detected_glb,
            "thermal_budget_path": detected_budget_path,
            "thermal_budget_sha256": detected_budget_sha256,
        },
        "board": {
            "width_mm": board_w,
            "height_mm": board_h,
            "thickness_mm": board_t,
            "thickness_source": thickness_source,
            "layer_count": len(board.get("copper") or []),
            "outline_mm": [
                [0.0, 0.0],
                [board_w, 0.0],
                [board_w, board_h],
                [0.0, board_h],
            ],
            "component_count": len(components),
        },
        "mounting_holes": mounting_holes,
        "height_limits": {
            "max_top_height_mm": _round4(max_top_mm),
            "max_top_z_mm": _round4(board_t + max_top_mm),
            "tallest_top_part": max_top_part,
            "interior_max_top_height_mm": _round4(interior_max_top_mm),
            "interior_max_top_z_mm": _round4(board_t + interior_max_top_mm),
            "tallest_interior_top_part": interior_max_top_part,
            "max_bottom_height_mm": _round4(max_bottom_mm),
            "min_bottom_z_mm": _round4(-max_bottom_mm),
            "tallest_bottom_part": max_bottom_part,
            "declared_max_height_mm": declared_max_h_mm,
        },
        "ports_by_direction": ports_by_direction,
        "ports": ports,
        "thermal_budget": (
            {
                "schema": budget_data.get("schema"),
                "ambient_max_c": budget_data.get("ambient_max_c"),
                "total_nominal_power_w": budget_data.get("total_nominal_power_w"),
                "total_peak_power_w": budget_data.get("total_peak_power_w"),
                "sku_cooling_profiles": budget_data.get("sku_cooling_profiles"),
            }
            if budget_data is not None
            else None
        ),
        "thermal_sources": thermal_sources,
        "rf_keepouts": rf_keepouts,
        "components": components,
    }
    contract["contract_sha256"] = compute_contract_sha256(contract)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return contract


def load_contract(path: str | Path) -> dict[str, Any]:
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    if not verify_contract_sha256(contract):
        raise ValueError(f"Contract SHA256 integrity verification failed: {path}")
    return contract
