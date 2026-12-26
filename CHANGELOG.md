# Changelog

All notable changes to **AI-MCAD** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-26

First stable open-source release of **AI-MCAD**, establishing an end-to-end, contract-driven, zero-fake-pass mechanical CAD, DFM/DFA, and electromechanical verification kernel backed by real OpenCASCADE B-Rep geometry and verified across two distinct production-grade PCB benchmarks (`Raspberry Pi 5 8-Layer SBC` and `STM32G431 4-Layer Industrial CAN/RS485/USB-C Controller`).

### Added

- **SHA256-Sealed Mechanical Contract Extractor (`ai_mcad/contract.py`)**:
  - Universal extraction of board outline, laminate thickness, NPTH mounting holes, 3D component envelopes, thermal targets (with SHA256-locked `thermal_power_budget.json` ingestion), RF keepouts, and companion STEP/GLB bindings from any `AI-EDA` `design.json`.
  - Exact coordinate transformation of component-local button `actuation_axis` (`+x/-x/+y/-y/+z/-z`, arbitrary rotation + bottom-side mirror) with safe legacy fallback (`resolve_button_actuation`).
  - Universal connector `mating_orientation` classification (`"right_angle"` vs `"vertical"`), preventing vertical top-entry connectors (e.g., `B4B-XH-A`, `TSW1x4`, `RPI_GPIO`) near board edges from being misrouted to side-wall cutouts.
  - Dual-axis screw terminal detection (`extract_tool_access`) emitting `tool_access_direction = "top"` and `tool_access_bbox_mm` for vertical screwdriver clearance above side-entry terminal blocks (e.g., Phoenix `1984633`).
  - Conformal port opening profile extractor (`extract_port_opening_profile`) for stadium USB-C, 45° chamfered trapezoid Micro-HDMI / HDMI, and tight rectangular receptacles.
- **Declarative `MCAD-IR/1` Structural Spec & Compiler Suite (`ai_mcad/ir.py`, `ai_mcad/processes/`)**:
  - **FDM / SLA / SLS 3D Print (`print3d.py`)**: Flush seamless interlocking shells (`internal_flush`, zero outer bezel pockets), 45°-self-supporting conformal stadium & trapezoid openings (`0.000 mm²` overhang), PCB-edge-concealing sills (`z_lo = bt + 0.02 mm`), support-free compliant cantilever actuator buttons aligned to right-angle tactile switches, automatic top screwdriver windows, and STEP / STL / multi-body 3MF export.
  - **3-Axis & 3+2-Axis Multi-Setup CNC Aluminum 6061-T6 (`cnc.py`)**: Integral heatsink fin decks, precision-milled interior thermal bosses (`0.500 mm` pad gap), metallic RF keepout windows, all internal concave vertical corners filleted `R >= 1.50 mm`, automatic multi-setup 3+2 side milling (`+Z/-Z/-Y` or `+Z/-Z/-X`) with analytical cylindrical fillets (`R >= 0.45 mm`), optional `0.25 mm × 45°` outer highlight chamfers, stepped neighbor-port fusion, and automatic DFA opposite-wall slide clearance.
  - **1.0 mm Sheet Metal 5052-H32 (`sheet_metal.py`)**: True 3D cylindrical bends (`R_i = 1.0 mm`) synchronized 1:1 with exact neutral-axis K-Factor (`K = 0.42`) unfolded laser-cutting flat patterns (layered DXF + SVG), smooth multi-segment stadium & trapezoid laser apertures, press-brake bend reliefs, PEM/brass standoffs, and `SM-03`-compliant open-end L-bay flange interrupts for dual-axis screw terminal screwdriver access.
- **Real Geometric DFM Auditors (`ai_mcad/dfm/`)**:
  - 3D Print (`FDM-01..04`): watertight manifold, inward raycast min wall thickness, true build-orientation overhang angle (`<= 45°`), and bridge span / floating island detection.
  - CNC (`CNC-01..05`): internal vertical concave corner radius (`R >= 1.50 mm`), multi-setup tool accessibility / undercut raycasting across declared `machining_setups`, pocket depth-to-width aspect ratio, min wall/fin thickness, and side-milling concave corner radius gate (`CNC-05`, `R >= 0.40 mm`, 0 sharp corners).
  - Sheet Metal (`SM-01..06`): `R_i / t`, min flange length, exact Shapely Euclidean cutout-to-bend-tangent distance (`>= 3.0 mm`), bend reliefs, flat-pattern non-self-intersection, and min web spacing.
- **Electromechanical B-Rep & Kinematic Verification Engine (`ai_mcad/assembly_verify.py`)**:
  - Exact OpenCASCADE `BRepAlgoAPI_Common` boolean collision detection against full PCB + all components (`0.0000 mm³`), inter-shell self-interference (`0.0000 mm³`), and companion commercial STEP cross-verification (`261` RPi5 solids & `181` STM32 solids, `0.0000 mm³`).
  - Real kinematic DFA insertion path gate (`verify_dfa_insertion`) verifying collision-free `vertical_drop`, 1/2-axis `slide_and_drop`, and angled `tilted_slide_in` (`3°..15°`) rigid-body assembly trajectories with lossless per-face broadphase culling.
  - Commercial cable plug overmold audit (`audit_cable_overmold`) reporting honest `clear` / `slim_boot_advisory` / `blocked` status and effective plug insertion depth.
  - Permanent hard gates for mounting coaxiality (`<= 0.05 mm`), thermal pad gap (`0.500 ± 0.05 mm`), RF keepout (`0.000 mm³`), port recess & top gap, button actuation axis & frontal plunger gap, connector mating axis (`mating_axis_matched`), and screw-terminal top screwdriver corridor (`tool_access_corridor`).
- **Manufacturing Drawings, Optical Light Pipes & Offline WebGL Viewer**:
  - Automatic 3-view HLR 2D manufacturing drawings (`ai_mcad/drawing_2d.py`) exporting `engineering_drawing.svg` + layered R2010 `engineering_drawing.dxf` (`OUTLINE`, `FEATURES`, `DIMS`, `TITLEBLOCK`) with process tolerances, mounting hole tables, and SHA256-stamped ISO title blocks.
  - Physical transparent PC/PMMA optical LED light pipes (`build_led_light_pipes`, `led_light_pipes.step`) hovering `0.35 mm` above 0603 LEDs with `0.15 mm` radial bore clearance, `+0.10 mm` top protrusion, and internal anti-fallout retention collars.
  - Zero-CDN, 100% offline WebGL PBR interactive inspector (`ai_mcad/viewer.py`) with multi-process switching, native AI-EDA GLB embedding, X-ray opacity, exploded view, XYZ cross-section clipping, translucent optical light pipes, unobstructed Z-staggered 3D port callouts, and live DFM/DFA telemetry HUD.
- **CLI, Stdio MCP Server & Portable Dual-Board Benchmarks**:
  - `ai-mcad` CLI (`extract`, `propose`, `build`, `pipeline`, `--version`) and 7-tool stdio MCP server (`ai-mcad-mcp`).
  - Portable cross-platform examples (`examples/rpi5_pipeline.py`, `examples/stm32_industrial_pipeline.py`) resolving upstream `AI-EDA` via `--design`, `$AIEDA_ROOT`, or sibling repository path.
  - `49/49` automated positive & negative pytest verification tests.

### Changed

- Removed all machine-specific absolute Windows paths from `examples/` and `tests/` in favor of portable `$AIEDA_ROOT` / sibling-path / CLI resolution.
- Elevated package metadata in `pyproject.toml` and `ai_mcad/__init__.py` from `0.1.0` to `1.0.0`.

## [0.1.0] - 2026-03-01

- Initial prototype of contract extraction, 3-process OpenCASCADE enclosure builders, basic DFM auditors, and interactive viewer.
