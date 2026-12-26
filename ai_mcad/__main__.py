"""Command-line interface for AI-MCAD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .assembly_verify import verify_assembly
from .contract import extract_mechanical_contract, load_contract
from .ir import VALID_PROCESSES, load_ir, propose_enclosure_ir, save_ir
from .processes.cnc import build_cnc_enclosure
from .processes.print3d import build_print3d_enclosure
from .processes.sheet_metal import build_sheet_metal_enclosure
from .viewer import build_webgl_viewer


def _builder(proc: str):
    if proc.endswith("3d_print"):
        return build_print3d_enclosure
    if proc == "cnc_3axis":
        return build_cnc_enclosure
    if proc == "sheet_metal":
        return build_sheet_metal_enclosure
    raise ValueError(f"Unsupported process: {proc}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="ai-mcad", description="AI-native 2D/3D Mechanical CAD & DFM Kernel")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract SHA256-sealed mechanical_contract.json from AI-EDA design.json")
    p_ext.add_argument("design_json")
    p_ext.add_argument("-o", "--output", required=True)

    p_prop = sub.add_parser("propose", help="Propose declarative MCAD-IR/1 JSON from contract")
    p_prop.add_argument("contract_json")
    p_prop.add_argument("-p", "--process", choices=VALID_PROCESSES, required=True)
    p_prop.add_argument("-o", "--output", required=True)

    p_bld = sub.add_parser("build", help="Compile MCAD-IR/1 via OpenCASCADE + real DFM + assembly verification")
    p_bld.add_argument("contract_json")
    p_bld.add_argument("ir_json")
    p_bld.add_argument("-o", "--output-dir", required=True)

    p_pipe = sub.add_parser("pipeline", help="Run all 3 processes + verification + WebGL PBR viewer on any AI-EDA design.json")
    p_pipe.add_argument("design_json")
    p_pipe.add_argument("-o", "--output-dir", required=True)

    args = parser.parse_args()

    if args.cmd == "extract":
        c = extract_mechanical_contract(args.design_json, args.output)
        print(json.dumps({"contract_sha256": c["contract_sha256"], "board": c["board"]}, indent=2))
    elif args.cmd == "propose":
        c = load_contract(args.contract_json)
        ir = propose_enclosure_ir(c, args.process)
        save_ir(ir, args.output)
        print(json.dumps({"process": ir["process"], "output": args.output}, indent=2))
    elif args.cmd == "build":
        c = load_contract(args.contract_json)
        ir = load_ir(args.ir_json)
        res = _builder(ir["process"])(c, ir, args.output_dir)
        ver = verify_assembly(c, res["solids"], ir=ir, output_path=Path(args.output_dir) / "assembly_verification.json")
        print(json.dumps({"dfm_passed": res["dfm"]["passed"], "assembly_passed": ver["passed"], "artifacts": res["artifacts"]}, indent=2))
    elif args.cmd == "pipeline":
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        c = extract_mechanical_contract(args.design_json, out / "mechanical_contract.json")
        bundles = {}
        for pk, subname, title in [
            ("fdm_3d_print", "print3d", "3D 打印 (PETG-CF)"),
            ("cnc_3axis", "cnc", "CNC 铝铠甲 (6061-T6)"),
            ("sheet_metal", "sheet_metal", "钣金机箱 (1.0mm 5052 Al)"),
        ]:
            ir = propose_enclosure_ir(c, pk)
            save_ir(ir, out / subname / "design_ir.json")
            res = _builder(pk)(c, ir, out / subname)
            ver = verify_assembly(c, res["solids"], ir=ir, output_path=out / subname / "assembly_verification.json")
            display_title = title
            if pk == "cnc_3axis" and len((ir.get("dfm_policy") or {}).get("machining_setups") or []) > 2:
                display_title = "CNC Aluminum (3+2 Axis, 6061-T6)"
            bundles[pk] = {
                "title": display_title,
                "material": (ir.get("material") or {}).get("name", ""),
                "solids": res["solids"],
                "metrics": res["metrics"],
                "dfm": res["dfm"],
                "verification": ver,
            }
        vpath = build_webgl_viewer(c, bundles, out / "viewer.html")
        print(json.dumps({"viewer_html": str(vpath), "all_passed": all(b["dfm"]["passed"] and b["verification"]["passed"] for b in bundles.values())}, indent=2))


if __name__ == "__main__":
    main()
