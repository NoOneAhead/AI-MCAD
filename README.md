<div align="center">

# AI-MCAD

**AI-Native Declarative 2D/3D Mechanical CAD, Real DFM/DFA Auditing & OpenCASCADE B-Rep Electromechanical Verification Kernel**

[![Version](https://img.shields.io/badge/version-v1.0.0-0ea5e9?style=for-the-badge)](https://github.com/NoOneAhead/AI-MCAD/blob/main/CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?style=for-the-badge)](https://github.com/NoOneAhead/AI-MCAD/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCASCADE / CadQuery](https://img.shields.io/badge/B--Rep-OpenCASCADE%20%2F%20CadQuery-f97316?style=for-the-badge)](https://cadquery.readthedocs.io/)
[![MCP Server](https://img.shields.io/badge/MCP-7%20Stdio%20Tools-8b5cf6?style=for-the-badge)](https://modelcontextprotocol.io/)
[![Tests](https://img.shields.io/badge/pytest-49%2F49%20passing-16a34a?style=for-the-badge)](https://github.com/NoOneAhead/AI-MCAD/tree/main/tests)

*Turn any SHA256-sealed PCB `design.json` into production-ready 3D-printed, 3+2-axis CNC aluminum, and K-Factor sheet-metal enclosures — with real B-Rep zero-interference proof, kinematic DFA assembly verification, 2D tolerance drawings, and a zero-CDN WebGL PBR inspector.*

[Quick Start](#quick-start) · [Architecture](#architecture--ecosystem) · [Manufacturing Processes](#manufacturing-processes) · [Verification Gates](#real-dfm--dfa-verification-gates) · [Dual-Board Benchmarks](#dual-board-verified-benchmarks) · [MCP Integration](#mcp-server-integration)

</div>

---

## Why AI-MCAD?

Traditional GUI-driven CAD systems rely on brittle mouse-picked topological face/edge IDs and implicit sketch histories that break whenever a PCB shifts a connector by 0.5 mm — making them fundamentally hostile to autonomous AI hardware agents.

**AI-MCAD** replaces fragile GUI macros with a deterministic, cryptographically traceable compilation pipeline:

1. **Single Hardware Source of Truth (SHA256-Bound)** — Extracts board outlines, laminate stackup, NPTH mounting holes, 3D component envelopes, conformal port profiles (`stadium` USB-C, `45°` trapezoid Micro-HDMI/HDMI, `rect` RJ45/USB/JST), button actuation axes, connector mating orientations, screw-terminal screwdriver windows, thermal budgets, and RF keepouts directly from [`AI-EDA`](https://github.com/NoOneAhead/AI-EDA) `design.json` into a SHA256-sealed `mechanical_contract.json`.
2. **Declarative `MCAD-IR/1` Constraint Spec** — Expresses walls, clearances, seam architecture, thermal pad gaps, RF keepout windows, and machining setups in clean version-controlled JSON — zero brittle topological face picking.
3. **Real OpenCASCADE B-Rep Compilation & Zero-Fake-Pass Gates** — Compiles true solid B-Rep geometry for **FDM 3D Printing**, **3+2 Axis Multi-Setup CNC Aluminum**, and **1.0 mm K-Factor Sheet Metal**, then subjects every part to real mesh/B-Rep/Shapely DFM audits, exact `BRepAlgoAPI_Common` collision checks against both contract envelopes and full multi-hundred-solid vendor STEP assemblies, and rigid-body kinematic DFA insertion trajectories.

---

## Architecture & Ecosystem

`AI-MCAD` operates standalone via Python/CLI or as an MCP peer alongside [`AI-EDA`](https://github.com/NoOneAhead/AI-EDA) (PCB layout & 3D STEP/GLB generation) and [`AI-FW`](https://github.com/NoOneAhead/AI-FW) (pin-contract-locked firmware generation), all sharing the exact same upstream `design.json` SHA256 hash.

```mermaid
flowchart LR
    subgraph EDA["AI-EDA (PCB Single Source of Truth)"]
        DJ["design.json<br/>+ thermal_power_budget.json"]
        STEP["Detailed PCB STEP<br/>(261 / 181 solids) & GLB"]
    end

    subgraph MCAD["AI-MCAD v1.0.0 (OpenCASCADE B-Rep Kernel)"]
        EXT["extract_mechanical_contract()<br/>SHA256-Sealed Contract"]
        IR["propose_enclosure_ir()<br/>Declarative MCAD-IR/1 JSON"]
        P3D["FDM / SLA / SLS<br/>45° Self-Supporting B-Rep"]
        CNC["3+2 Axis CNC 6061-T6<br/>Multi-Setup Thermal Armor"]
        SM["5052-H32 Sheet Metal<br/>3D Bends + 1:1 K-Factor Flat"]
        GATE["Real DFM + B-Rep Collision<br/>+ Kinematic DFA + Overmold Gates"]
        OUT["STEP / STL / 3MF / Laser DXF<br/>3-View SVG+DXF Drawings<br/>LED Light Pipes + WebGL Viewer"]
    end

    subgraph FW["AI-FW (Firmware Peer)"]
        FWC["Hardware Pin Contract<br/>& Validated Firmware"]
    end

    DJ -->|"SHA256 Lock"| EXT
    DJ -.->|"Same SHA256"| FWC
    EXT --> IR
    IR --> P3D & CNC & SM
    P3D & CNC & SM --> GATE
    STEP -->|"Exact B-Rep Cross-Check"| GATE
    GATE --> OUT
```

---

## Manufacturing Processes

Every board compiles cleanly across all three distinct manufacturing domains from the exact same `mechanical_contract.json`:

| Capability | FDM 3D Print (`PETG-CF`) | 3+2 Axis CNC (`AL 6061-T6`) | Sheet Metal (`1.0 mm AL 5052-H32`) |
| --- | --- | --- | --- |
| **Shell Architecture** | Flush dual-shell (`internal_flush`, zero outer bezel pockets) | Unibody 3+2 thermal armor + flat baseplate with FR4-hiding sills | 4-flange folded base tray + butt-seam U-cover + M2.5 PEM standoffs |
| **Conformal Port Openings** | 45° self-supporting stadium octagon (USB-C) & 45° trapezoid (Micro-HDMI), `0.40 mm` clearance | Analytical `R >= 0.45 mm` side-milled stadium & rounded trapezoid + `0.25 × 45°` outer highlight chamfer | True multi-segment arc stadium & 45° trapezoid laser-cut holes synchronized 1:1 to 2D DXF |
| **FR4 Edge Concealment** | Sills clamped at `z_lo = bt + 0.02 mm` hiding PCB edge | Continuous `1.47 mm` aluminum beam under side-milled ports + `1.58 mm` base sills | Closed flange ports above `z = 1.62 mm` (`>= 1.50 mm` lower edge web) |
| **Thermal & RF Handling** | Convection vent grille + non-metallic RF transparency | Precision-milled interior thermal bosses (`0.500 mm` pad gap) + integral fins + milled RF window | Laser-cut RF window + convection slots clearing all bend zones by `>= 3.0 mm` |
| **User Controls & Tooling** | Compliant 45° cantilever side button + top screwdriver windows + optical LED light pipes | Top screwdriver windows (`R >= 1.65 mm`, auto-cleared from fins) + optical LED light pipes | `SM-03`-compliant open-end L-bay flange interrupts for screw-terminal top screwdriver access |
| **Manufacturing Exports** | `*.step`, `*.stl`, multi-body `*.3mf`, `led_light_pipes.step`, 3-view `engineering_drawing.{svg,dxf}` | `*.step`, `led_light_pipes.step`, per-part HLR DXF/SVG, 3-view `engineering_drawing.{svg,dxf}` | 3D folded `*.step`, 1:1 K-Factor laser flat `*.{dxf,svg}`, 3-view `engineering_drawing.{svg,dxf}` |
| **Real DFM Rules Enforced** | `FDM-01..04` (`0.000 mm²` overhang, min wall `>= 1.2 mm`, bridge span) | `CNC-01..05` (`R >= 1.50 mm` vertical, multi-setup `0.0 mm²` undercut, `R >= 0.40 mm` side-mill) | `SM-01..06` (`R_i/t >= 1.0`, flange `>= 5.0 mm`, hole-to-bend `>= 3.0 mm`, reliefs, web `>= 1.5 mm`) |

---

## Real DFM & DFA Verification Gates

All 8 electromechanical verification gates execute real OpenCASCADE / `trimesh` / `shapely` math — never mock flags:

1. **Exact B-Rep Boolean Interference (`0.0000 mm³`)**: Runs `BRepAlgoAPI_Common` against the PCB substrate + every component envelope AND inter-shell self-interference (including optical LED light pipes & PEM standoffs).
2. **Detailed Vendor STEP Cross-Verification (`0.0000 mm³`)**: Imports companion `AI-EDA` detailed STEP assemblies (`261` solids on RPi5, `181` solids on STM32) and checks every single solid against every enclosure body.
3. **Real Kinematic DFA Insertion Path Gate (`verify_dfa_insertion`)**: Proves the complete PCB can physically assemble into every enclosure shell along a continuous collision-free rigid-body path (`vertical_drop`, 1-axis/2-axis `slide_and_drop`, or `3°..15°` `tilted_slide_in`), with `0.0000 mm³` B-Rep interference at every sampled pose.
4. **Actuation-Axis & Mating-Axis Consistency**: Validates component-local button `actuation_axis` transforms + frontal plunger gap (`[0.05, 1.0] mm`), and blocks vertical connectors (`B4B-XH-A`, `TSW1x4`) from being misrouted to side walls (`mating_axis_matched`).
5. **Dual-Axis Screw Terminal Screwdriver Corridor (`tool_access_corridor`)**: Verifies an unobstructed `3.2 mm` vertical `+Z` screwdriver shaft corridor (`0.0000 mm³` obstruction) above every side-entry screw terminal block.
6. **Commercial Cable Overmold Audit (`audit_cable_overmold`)**: Probes real plug boot envelopes (USB-C `12.0×6.5 mm`, Micro-HDMI `10.5×6.5 mm`, RJ45 `14.5×13.5 mm`, USB-A `15.5×8.5 mm`) and reports honest `clear` / `slim_boot_advisory` / `blocked` classification and remaining metallic engagement depth.
7. **Thermal Pad Gap & RF Keepout**: Measures exact `BRepExtrema_DistShapeShape` thermal boss clearance (`0.500 ± 0.05 mm`) and verifies `0.000 mm³` metallic obstruction above Wi-Fi/BLE transceivers.
8. **Mounting Coaxiality & Port Flushness**: Extracts real vertical cylindrical bore axes from B-Rep solids (`<= 0.05 mm` eccentricity) and raycasts local panel recess (`[-1.5, +1.2] mm`) and port ceiling gap (`[0.15, 1.25] mm`).

---

## Dual-Board Verified Benchmarks

Both benchmarks run end-to-end through the **exact same board-agnostic compiler and verifier kernels** with zero board-specific hardcoding:

### Benchmark 1 — Raspberry Pi 5 8-Layer SBC (`85.0 × 56.0 × 1.6 mm`, 77 parts, 261-solid STEP)

- Upstream `design_sha256`: `4d54f5af25987db6...c4c0` · Contract SHA256: `7ed8b03fc68ea2da...1051`
- Ports: East RJ45 + 2× USB-A · South USB-C (`stadium`) + 2× Micro-HDMI (`trapezoid`) · West right-angle `SW_PWR` + PCIe FPC + bottom microSD · Top 40-pin GPIO + MIPI CSI/DSI + internal FAN/UART + dual LEDs (`D_PWR`/`D_ACT`) · Thermal: `U_SOC` & `U_DRAM` · RF: `U_WIFI`

| Process | DFM | B-Rep Interf. | 261-Solid STEP | Coaxiality | Kinematic DFA Mode | Overmold (`c/s/b`) | Thermal / RF | LED Pipes | Mass |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: | :---: | :---: |
| **FDM 3D Print** (`PETG-CF`) | **PASS** (`0.0 mm²` ovh) | `0.0000 mm³` | `0.0000 mm³` | `0.0000 mm` | `tilted_slide_in` West `9.0°` / `vertical_drop` | `3 / 3 / 0` | N/A (non-metal) | `2×` (`0.35 mm` gap) | `42.73 g` |
| **3+2 CNC Armor** (`6061-T6`, `+Z/-Z/-Y`) | **PASS** (`CNC-01..05`) | `0.0000 mm³` | `0.0000 mm³` | `0.0000 mm` | `slide_and_drop` North `+0.68 mm` / `vertical_drop` | `3 / 3 / 0` | `0.500 / 0.500 mm` · RF `0.0` | `2×` (`0.35 mm` gap) | `129.20 g` |
| **Sheet Metal** (`1.0 mm 5052-H32`) | **PASS** (`SM-01..06`) | `0.0000 mm³` | `0.0000 mm³` | `0.0000 mm` | `slide_and_drop` `N+W [-1.55, 0.38] mm` | `3 / 3 / 0` | RF `0.000 mm³` | Laser viewport | `45.49 g` |

### Benchmark 2 — STM32G431 4-Layer Industrial CAN/RS485/USB-C (`80.0 × 56.0 × 1.6 mm`, 45 parts, 181-solid STEP)

- Upstream `design_sha256`: `eca5167dd7bb239e...768c` · Contract SHA256: `a0097f04a369...`
- Ports: West flush USB-C (`stadium`, `xmin = -1.20 mm`) + Phoenix 4P screw terminal `J_BUS` (`1984633`, West wire entry + Top screwdriver access) · East flush right-angle `J_DAQ` (`S4B-XH-A`, `xmax = 82.10 mm`) · Top `J_SWD` (`TSW1x4`) + dual LEDs (`D_ACT`/`D_PWR`) · Thermal: `U_MCU` & `U_LDO`

| Process | DFM | B-Rep Interf. | 181-Solid STEP | Coaxiality | Kinematic DFA Mode | `J_USBC` / `J_DAQ` Recess | `J_BUS` Top Tool | Overmold (`c/s/b`) | Mass |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: | :---: | :---: |
| **FDM 3D Print** (`PETG-CF`) | **PASS** (`0.0 mm²` ovh) | `0.0000 mm³` | `0.0000 mm³` | `0.0000 mm` | `vertical_drop` (all shells) | `0.90` / `0.00 mm` | `0.0000 mm³` | `0 / 1 / 0` | `38.40 g` |
| **3+2 CNC Armor** (`6061-T6`, `+Z/-Z/-X`) | **PASS** (`CNC-01..05`) | `0.0000 mm³` | `0.0000 mm³` | `0.0000 mm` | `tilted_slide_in` West `6.0°` (`+0.95 mm`) | `0.95` / `0.05 mm` | `0.0000 mm³` | `0 / 1 / 0` | `107.53 g` |
| **Sheet Metal** (`1.0 mm 5052-H32`) | **PASS** (`SM-01..06`) | `0.0000 mm³` | `0.0000 mm³` | `0.0000 mm` | `slide_and_drop` East `+0.18 mm` | `0.90` / `0.00 mm` | `0.0000 mm³` | `0 / 1 / 0` | `39.39 g` |

> **Deliverables generated per board**: Full 3-process STEP AP214 / STL / 3MF assemblies, 1:1 K-Factor laser-cutting DXF/SVG flat patterns, 3-view ISO tolerance engineering drawings (`engineering_drawing.svg` + layered R2010 `engineering_drawing.dxf`), standalone `led_light_pipes.step`, SHA256-locked JSON verification reports, and a zero-CDN interactive WebGL PBR `viewer.html` (with X-ray opacity, exploded view, XYZ hardware cross-section clipping, translucent optical light pipes, and unobstructed Z-staggered 3D port labels).

---

## Quick Start

### Installation

```bash
git clone https://github.com/NoOneAhead/AI-MCAD.git
cd AI-MCAD
python -m pip install -e ".[dev]"
```

### Run on Any AI-EDA Board via CLI

```bash
# 1. Full 3-process pipeline (contract + 3D Print + CNC + Sheet Metal + DFM/DFA + Drawings + WebGL Viewer)
ai-mcad pipeline /path/to/design.json -o build/my-board

# 2. Step-by-step declarative workflow
ai-mcad extract /path/to/design.json -o build/my-board/mechanical_contract.json
ai-mcad propose build/my-board/mechanical_contract.json -p cnc_3axis -o build/my-board/cnc/design_ir.json
ai-mcad build build/my-board/mechanical_contract.json build/my-board/cnc/design_ir.json -o build/my-board/cnc
```

### Run the Dual-Board Benchmark Pipelines

Both example scripts automatically resolve `AIEDA_ROOT` (environment variable) or a sibling `../AI-EDA` checkout, or accept an explicit `--design` flag:

```bash
python examples/rpi5_pipeline.py
python examples/stm32_industrial_pipeline.py

# Or specify an explicit design.json path:
python examples/stm32_industrial_pipeline.py --design /path/to/design.json --build-dir build/stm32
```

### Run the Verification Test Suite

```bash
pytest -v
```

---

## MCP Server Integration

`AI-MCAD` ships a standard **Model Context Protocol (stdio)** server (`ai-mcad-mcp`) exposing 7 structured tools for AI hardware engineering agents.

### `mcp_config.json`

```json
{
  "mcpServers": {
    "AI-MCAD": {
      "command": "ai-mcad-mcp",
      "args": []
    }
  }
}
```

### Available MCP Tools

| Tool | Mode | Purpose |
| --- | :---: | --- |
| `extract_pcb_contract` | Write | Parse any `AI-EDA` `design.json` into a SHA256-sealed `mechanical_contract.json` |
| `inspect_contract` | Read | Verify contract SHA256 integrity and summarize board, ports, thermals & RF zones |
| `propose_enclosure_ir` | Write | Generate declarative `MCAD-IR/1` JSON for 3D Print, 3+2 CNC, or Sheet Metal |
| `build_enclosure` | Write | Compile `MCAD-IR/1` via OpenCASCADE -> STEP/STL/3MF/DXF/SVG + DFM + B-Rep/DFA verification |
| `audit_dfm` | Read | Run standalone real geometric DFM auditing on any STEP solid |
| `verify_assembly` | Write | Run B-Rep interference, STEP cross-check, DFA insertion, coaxiality, thermal, port & RF verification |
| `build_viewer` | Write | Build a self-contained offline WebGL PBR HTML assembly viewer across processes |

---

## Honest Engineering Scope & Limitations

> [!IMPORTANT]
> **AI-MCAD v1.0.0** verifies real 3D B-Rep geometry, manufacturing DFM rules, rigid-body kinematic assembly paths, thermal boss contact clearances, and RF keepout apertures. It does **not** currently perform:
> - **CFD conjugate heat transfer / steady-state thermal simulation** (thermal pad gaps and fin geometries are verified geometrically, not solved via Navier-Stokes CFD).
> - **Structural FEA** (drop impact, vibration modal analysis, cantilever snap-fit fatigue life, or fastener preload torque).
> - **Injection molding draft / mold-flow analysis** (current compilers target FDM/SLA/SLS 3D printing, 3 / 3+2-axis CNC milling, and 1.0 mm brake-formed sheet metal).
> - **EMI/EMC full-wave field simulation** (RF windows verify zero metallic obstruction directly above transceiver keepouts, not full-wave radiation patterns).
>
> All generated enclosures should undergo standard **EVT first-article physical fit-check and environmental validation** before volume production.

---

## Repository Layout

```text
AI-MCAD/
├── ai_mcad/
│   ├── contract.py           # SHA256 mechanical contract, actuation/mating axes, tool access, port profiles
│   ├── ir.py                 # Declarative MCAD-IR/1 schema, proposer & contract binding validator
│   ├── geometry.py           # OpenCASCADE B-Rep primitives, conformal cutters, LED light pipes, HLR
│   ├── drawing_2d.py         # Automatic 3-view ISO tolerance engineering drawings (SVG + layered R2010 DXF)
│   ├── assembly_verify.py    # B-Rep interference, STEP cross-check, kinematic DFA, cable overmold & port gates
│   ├── viewer.py             # Zero-CDN offline WebGL PBR inspector with Z-staggered 3D port callouts
│   ├── mcp_server.py         # 7-tool stdio Model Context Protocol server
│   ├── dfm/                  # Real geometric DFM auditors (print3d_dfm, cnc_dfm, sheet_metal_dfm)
│   └── processes/            # OpenCASCADE enclosure compilers (print3d, cnc, sheet_metal)
├── examples/                 # Portable dual-board benchmark scripts (RPi5 8L & STM32 4L)
├── tests/                    # 49 positive & negative geometric, DFM, DFA, drawing & generalization tests
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE
```

---

## Contributing & License

- Contributions are welcome — please review [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Released under the [MIT License](LICENSE).
