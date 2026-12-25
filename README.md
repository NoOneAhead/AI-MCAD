# AI-MCAD

**AI-Native Declarative 2D/3D Mechanical CAD, Real Geometric DFM, and Electromechanical Verification Kernel**

`AI-MCAD` is a standalone open-source mechanical structure design and manufacturing engine built to collaborate as an MCP peer alongside **AI-EDA** (`E:\Project\AI-EDA`) and **OpenHardwareAtlas** (`E:\Project\OpenHardwareAtlas`).

Instead of fragile mouse-driven 2D sketches and topological face/edge picking, AI agents author **declarative semantic constraint JSON (`MCAD-IR/1`)** cryptographically bound (`SHA256`) to a PCB mechanical contract extracted from any AI-EDA `design.json`. OpenCASCADE B-Rep (`cadquery` / `OCP`), `trimesh`, `shapely`, and `ezdxf` then compile real manufacturing deliverables and enforce **genuine geometric DFM & B-Rep collision checks** (zero fake passes).

---

## Architecture & Closed-Loop Pipeline

```
AI-EDA design.json (any board)
        │
        ▼
[1] ai_mcad/contract.py  ──▶  mechanical_contract.json (deterministic SHA256)
        │                      • Board outline, stackup thickness, NPTH mounting holes
        │                      • Exact 3D envelopes of all components
        │                      • Directional ports (east/west/south/north/top/bottom)
        │                      • Height limits, thermal targets (U_SOC/U_DRAM), RF keepouts (U_WIFI)
        ▼
[2] ai_mcad/ir.py        ──▶  Declarative Semantic Constraint IR (MCAD-IR/1 JSON)
        │
        ├──▶ [2a] 3D Print (FDM/SLA/SLS)     ──▶ STEP / STL / 3MF + trimesh DFM
        ├──▶ [2b] 3-Axis CNC (AL 6061-T6)    ──▶ STEP AP214 + HLR 2D DXF/SVG + B-Rep CNC DFM
        └──▶ [2c] Sheet Metal (5052 Al 1mm)  ──▶ Folded 3D STEP + 1:1 K-Factor Flat DXF/SVG + Shapely DFM
        │
        ▼
[3] ai_mcad/assembly_verify.py ──▶ OpenCASCADE BRepAlgoAPI_Common Boolean Verification
        │                           • PCB + all components interference_volume_mm3 == 0.0
        │                           • Companion commercial STEP cross-verification
        │                           • Mounting hole coaxiality (<= 0.05 mm)
        │                           • Thermal pad gap measurement (0.500 ± 0.05 mm)
        │                           • Port mating corridor & RF keepout verification
        ▼
[4] ai_mcad/viewer.py    ──▶ Self-contained WebGL PBR Electromechanical Inspector (HTML)
[5] ai_mcad/mcp_server.py ──▶ Standard stdio MCP Server (`ai-mcad-mcp`)
```

---

## Benchmark Closed-Loop Results (Raspberry Pi 5 — 8-Layer Commercial Mainboard)

Target PCB: `E:\Project\AI-EDA\build\raspberry-pi-5-8L\design.json` (`85.0 × 56.0 × 1.6 mm`, 75 components, 4× Ø2.75 mm NPTH mounting holes, East RJ45/USB3/USB2, South USB-C/dual micro-HDMI, West power switch/LEDs/PCIe FFC/bottom microSD, Top 40-pin GPIO/MIPI CSI+DSI/fan/UART, primary thermal targets `U_SOC` BCM2712 & `U_DRAM` LPDDR4X, RF keepout `U_WIFI` CYW43455).

| Process | Material | Mass | Real DFM | B-Rep PCB Interference (75 parts) | Commercial STEP Interference (227 solids) | Mounting Coaxiality | Special Engineering Checks |
|---|---|---:|---|---:|---:|---:|---|
| **3D Print (`fdm_3d_print`)** | PETG-CF | 53.50 g | **PASS** (watertight, wall ≥ 1.30 mm, overhang ≤ 45°, max bridge 13.20 mm ≤ 15 mm) | **0.0000 mm³** | **0.0000 mm³** | **0.0000 mm** | Interlocking dual shell, M2.5 heat-set insert bosses, 45°-printed cantilever `SW_PWR` button, 21-slot vent grille |
| **CNC 3-Axis (`cnc_3axis`)** | AL 6061-T6 | 145.29 g | **PASS** (concave R ≥ 1.60 mm / 0 sharp edges, 0.000 mm² undercut, aspect ≤ 3.89, wall/fin ≥ 1.00 mm) | **0.0000 mm³** | **0.0000 mm³** | **0.0000 mm** | Exterior heatsink fins, `U_SOC` & `U_DRAM` thermal bosses **0.500 mm** pad gap, `U_WIFI` RF open window (**0.000 mm³** metal), HLR 2D DXF/SVG drawings |
| **Sheet Metal (`sheet_metal`)** | 1.0 mm AL 5052-H32 | 51.68 g | **PASS** (`R_i/t = 1.00`, flange ≥ 8.80 mm, hole-to-bend ≥ 3.20 mm, corner reliefs valid, flat non-overlapping) | **0.0000 mm³** | **0.0000 mm³** | **0.0000 mm** | True cylindrical bends (`K = 0.42`, `BA = 2.2305 mm`), 1:1 laser-cut DXF flat blanks (`CUT_OUTER`, `CUT_INNER`, `BEND_UP`/`BEND_DOWN`), `U_WIFI` RF open window |

---

## Quick Start

### Run End-to-End RPi5 Pipeline (All 3 Processes + WebGL PBR Viewer)
```bash
python examples/rpi5_pipeline.py
```

### Run CLI on Any AI-EDA `design.json`
```bash
python -m ai_mcad pipeline <path/to/design.json> -o build/my-board
```

### Start Standard stdio MCP Server
```bash
python -m ai_mcad.mcp_server
```

Available MCP tools:
- `extract_pcb_contract` — extract SHA256-sealed `mechanical_contract.json` from any AI-EDA `design.json`
- `inspect_contract` — verify SHA256 and inspect board/hole/port/thermal/RF constraints
- `propose_enclosure_ir` — generate declarative `MCAD-IR/1` JSON (`fdm_3d_print`, `sla_3d_print`, `sls_3d_print`, `cnc_3axis`, `sheet_metal`)
- `build_enclosure` — compile via OpenCASCADE into STEP/STL/3MF/DXF/SVG + real DFM + optional B-Rep verification
- `audit_dfm` — standalone real geometric DFM audit on exported STEP solids
- `verify_assembly` — OpenCASCADE B-Rep boolean interference, coaxiality, thermal gap, port corridor & RF keepout verification
- `build_viewer` — export self-contained WebGL PBR electromechanical HTML viewer

### Run Positive & Negative Test Suite
```bash
pytest -v
```
