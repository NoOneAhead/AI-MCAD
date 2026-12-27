"""End-to-end Raspberry Pi 5 (8-Layer Commercial Mainboard) 3-Process AI-MCAD Pipeline.

Executes the full electromechanical closed loop:
1. Extract SHA256-sealed mechanical_contract.json from AI-EDA design.json
2. Propose declarative MCAD-IR/1 JSON specs for 3D Print, CNC 6061-T6, and 5052 Sheet Metal
3. Compile all 3 processes via OpenCASCADE -> STEP / STL / 3MF / HLR DXF+SVG / Flat Pattern DXF+SVG
4. Run real geometric DFM audits (trimesh / B-Rep / Shapely — zero fake passes)
5. Run OpenCASCADE B-Rep boolean interference, coaxiality, thermal pad gap, port clearance & RF keepout checks
6. Build interactive WebGL PBR electromechanical assembly viewer combining all 3 processes + 75-part PCB
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_mcad.assembly_verify import verify_assembly
from ai_mcad.contract import extract_mechanical_contract
from ai_mcad.ir import propose_enclosure_ir, save_ir
from ai_mcad.processes.cnc import build_cnc_enclosure
from ai_mcad.processes.print3d import build_print3d_enclosure
from ai_mcad.processes.sheet_metal import build_sheet_metal_enclosure
from ai_mcad.viewer import build_webgl_viewer


def default_design_path() -> Path:
    aieda_root = Path(os.environ["AIEDA_ROOT"]) if os.environ.get("AIEDA_ROOT") else (ROOT.parent / "AI-EDA")
    return aieda_root / "build" / "raspberry-pi-5-8L" / "design.json"


def run_rpi5_benchmark(
    design_path: Path | None = None,
    build_dir: Path = ROOT / "build" / "raspberry-pi-5-8L",
) -> dict:
    design_path = Path(design_path) if design_path is not None else default_design_path()
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    contract_path = build_dir / "mechanical_contract.json"
    contract = extract_mechanical_contract(design_path, contract_path)
    print(f"[1/4] Extracted PCB contract: {contract['board']['width_mm']}x{contract['board']['height_mm']}x{contract['board']['thickness_mm']} mm "
          f"({contract['board']['component_count']} parts, SHA256={contract['contract_sha256'][:12]}...)")

    specs = [
        ("fdm_3d_print", "print3d", "3D 打印 (PETG-CF)", build_print3d_enclosure),
        ("cnc_3axis", "cnc", "CNC 铝铠甲 (6061-T6)", build_cnc_enclosure),
        ("sheet_metal", "sheet_metal", "钣金机箱 (1.0mm 5052 Al)", build_sheet_metal_enclosure),
    ]

    bundles = {}
    summary = {"contract_sha256": contract["contract_sha256"], "processes": {}}

    for proc_key, subdir, title, builder in specs:
        out = build_dir / subdir
        ir = propose_enclosure_ir(contract, proc_key)
        save_ir(ir, out / "design_ir.json")
        res = builder(contract, ir, out)
        ver = verify_assembly(
            contract, res["solids"], ir=ir, output_path=out / "assembly_verification.json", require_hardware=True
        )

        display_title = title
        if proc_key == "cnc_3axis" and len((ir.get("dfm_policy") or {}).get("machining_setups") or []) > 2:
            display_title = "CNC Aluminum (3+2 Axis, 6061-T6)"

        bundles[proc_key] = {
            "title": display_title,
            "material": (ir.get("material") or {}).get("name", ""),
            "solids": res["solids"],
            "metrics": res["metrics"],
            "dfm": res["dfm"],
            "verification": ver,
        }
        summary["processes"][proc_key] = {
            "dfm_passed": res["dfm"]["passed"],
            "assembly_passed": ver["passed"],
            "interference_volume_mm3": ver["interference_volume_mm3"],
            "self_interference_volume_mm3": ver["self_interference_volume_mm3"],
            "companion_step_passed": (ver.get("companion_step_verification") or {}).get("passed"),
            "companion_step_solids": (ver.get("companion_step_verification") or {}).get("step_solid_count"),
            "companion_step_interference_mm3": (ver.get("companion_step_verification") or {}).get("interference_volume_mm3"),
            "max_coaxiality_mm": ver["mounting_coaxiality"]["max_eccentricity_mm"],
            "thermal_pad_gaps": ver["thermal_pad_gaps"]["interfaces"],
            "ports_passed": ver["port_clearances"]["passed"],
            "rf_keepout_passed": ver["rf_keepout"]["passed"],
            "dfa_insertion": ver["dfa_insertion"],
            "cable_overmold_audit": ver["cable_overmold_audit"],
            "hardware_parts_present": ver["hardware_parts_present"],
            "hardware": res["metrics"].get("hardware", {}),
            "mechanical_bom": res["metrics"].get("mechanical_bom", {}),
            "led_light_pipes": res["metrics"].get("led_light_pipes", []),
            "mass_g": res["metrics"]["total_mass_g"],
            "total_assembly_mass_g": res["metrics"].get("total_assembly_mass_g", res["metrics"]["total_mass_g"]),
            "artifacts": res["artifacts"],
        }
        dfa_str = "PASS" if ver["dfa_insertion"]["passed"] else "FAIL"
        hw_chk = ver["hardware_parts_present"]
        hw_str = f"{'PASS' if hw_chk['passed'] else 'FAIL'}({hw_chk['total_hardware_solids']})"
        co_sum = ver["cable_overmold_audit"]
        print(
            f"[2/4] {proc_key:13s} | DFM={str(res['dfm']['passed']):5s} | ASM={str(ver['passed']):5s} | "
            f"DFA={dfa_str} | HW={hw_str} | Interf={ver['interference_volume_mm3']:.4f} mm3 | "
            f"STEP={ver['companion_step_verification']['interference_volume_mm3'] if ver.get('companion_step_verification') else 'N/A'} mm3 | "
            f"Coax={ver['mounting_coaxiality']['max_eccentricity_mm']:.4f} mm | "
            f"Ports={ver['port_clearances']['passed']} | RF={ver['rf_keepout']['passed']} | "
            f"Overmold={co_sum['clear_count']}c/{co_sum['slim_boot_advisory_count']}s/{co_sum['blocked_count']}b | "
            f"Mass={res['metrics'].get('total_assembly_mass_g', res['metrics']['total_mass_g'])} g"
        )
        if not res["dfm"]["passed"]:
            for pn, pr in res["dfm"]["parts"].items():
                for chk in pr["checks"]:
                    if not chk["passed"]:
                        print(f"    DFM FAIL [{pn}] {chk['rule_id']}: {chk['message']} | {chk['details']}")
        if not ver["passed"]:
            if ver["collisions"]:
                print(f"    COLLISIONS: {ver['collisions']}")
            if ver["self_collisions"]:
                print(f"    SELF COLLISIONS: {ver['self_collisions']}")
            if not ver["dfa_insertion"]["passed"]:
                print(f"    DFA FAIL: {ver['dfa_insertion']}")
            if not ver["hardware_parts_present"]["passed"]:
                print(f"    HW FAIL: {ver['hardware_parts_present']}")
            bad_ports = [p for p in ver["port_clearances"]["ports"] if not p["passed"]]
            if bad_ports:
                print(f"    BAD PORTS: {bad_ports}")

    viewer_path = build_webgl_viewer(contract, bundles, build_dir / "viewer.html")
    summary["viewer_html"] = str(viewer_path)
    (build_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[3/4] Built interactive WebGL PBR viewer: {viewer_path} ({viewer_path.stat().st_size / 1024:.1f} KB)")
    all_ok = all(p["dfm_passed"] and p["assembly_passed"] for p in summary["processes"].values())
    print(f"[4/4] END-TO-END CLOSED LOOP: {'ALL PASS' if all_ok else 'ISSUES FOUND'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Raspberry Pi 5 3-process AI-MCAD benchmark pipeline.")
    parser.add_argument("--design", type=Path, default=None, help="Path to AI-EDA design.json (default: $AIEDA_ROOT or ../AI-EDA)")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build" / "raspberry-pi-5-8L", help="Output directory for generated artifacts")
    args = parser.parse_args()
    run_rpi5_benchmark(design_path=args.design, build_dir=args.build_dir)


if __name__ == "__main__":
    main()
