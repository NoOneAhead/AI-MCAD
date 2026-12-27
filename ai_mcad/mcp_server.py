"""Model Context Protocol (stdio) server for AI-MCAD.

Peer to AI-EDA and AI-FW: exposes declarative 2D/3D mechanical CAD
compilation, real geometric DFM auditing, OpenCASCADE B-Rep interference verification,
and WebGL PBR viewer generation over standard stdio MCP.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import cadquery as cq
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .assembly_verify import verify_assembly as _verify_assembly
from .contract import extract_mechanical_contract, load_contract, verify_contract_sha256
from .dfm.cnc_dfm import audit_cnc_shape
from .dfm.print3d_dfm import audit_print3d_shape
from .dfm.sheet_metal_dfm import audit_sheet_metal_flat_pattern
from .ir import VALID_PROCESSES, load_ir, propose_enclosure_ir as _propose_ir, save_ir, validate_ir
from .processes.cnc import build_cnc_enclosure
from .processes.print3d import build_print3d_enclosure
from .processes.sheet_metal import build_sheet_metal_enclosure
from .viewer import build_webgl_viewer

ProcessKind = Literal["fdm_3d_print", "sla_3d_print", "sls_3d_print", "cnc_3axis", "sheet_metal"]

app = MCPServer(
    "AI-MCAD",
    instructions=(
        "AI 原生声明式 2D/3D 机械结构设计与制造内核（OpenCASCADE B-Rep）。"
        "先调用 extract_pcb_contract 从 AI-EDA design.json 提取带 SHA256 的机械合约，"
        "再用 propose_enclosure_ir 生成声明式 MCAD-IR/1 JSON，最后调用 build_enclosure / verify_assembly / build_viewer 完成闭环。"
        "所有 DFM 与干涉校验均基于真实 B-Rep/网格几何计算，不得忽略失败项。"
    ),
    log_level="WARNING",
)

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def _select_builder(process: str):
    if process.endswith("3d_print"):
        return build_print3d_enclosure
    if process == "cnc_3axis":
        return build_cnc_enclosure
    if process == "sheet_metal":
        return build_sheet_metal_enclosure
    raise ToolError(f"Unsupported process: {process!r}")


@app.tool(annotations=WRITE, structured_output=True)
def extract_pcb_contract(
    design_path: str,
    output_path: str = "",
    companion_step_path: str = "",
) -> dict[str, Any]:
    """从任意 AI-EDA design.json 提取板框、安装孔、各方向接口真实 3D 包络、器件限高、发热 IC 与 RF 窗口，输出带 SHA256 的 mechanical_contract.json。"""
    try:
        contract = extract_mechanical_contract(
            design_path=design_path,
            output_path=output_path or None,
            companion_step_path=companion_step_path or None,
        )
    except Exception as exc:
        raise ToolError(f"Failed to extract mechanical contract: {exc}") from exc

    return {
        "contract_sha256": contract["contract_sha256"],
        "output_path": str(Path(output_path).resolve()) if output_path else None,
        "board": contract["board"],
        "mounting_holes": contract["mounting_holes"],
        "height_limits": contract["height_limits"],
        "ports_by_direction": contract["ports_by_direction"],
        "thermal_sources": [
            {"id": t["id"], "priority": t["priority"], "top_z_mm": t["top_z_mm"]}
            for t in contract["thermal_sources"]
        ],
        "rf_keepouts": [{"id": r["id"], "keepout_window_mm": r["keepout_window_mm"]} for r in contract["rf_keepouts"]],
        "companion_step_path": contract["source"].get("companion_step_path"),
    }


@app.tool(annotations=READ, structured_output=True)
def inspect_contract(contract_path: str) -> dict[str, Any]:
    """校验机械合约 SHA256 并返回板框、安装孔、端口、热源与 RF 禁屏蔽区摘要。"""
    try:
        contract = load_contract(contract_path)
    except Exception as exc:
        raise ToolError(f"Invalid or unreadable contract: {exc}") from exc
    return {
        "valid_sha256": verify_contract_sha256(contract),
        "contract_sha256": contract["contract_sha256"],
        "board": contract["board"],
        "mounting_holes": contract["mounting_holes"],
        "height_limits": contract["height_limits"],
        "ports_by_direction": contract["ports_by_direction"],
        "thermal_sources": contract["thermal_sources"],
        "rf_keepouts": contract["rf_keepouts"],
    }


@app.tool(annotations=WRITE, structured_output=True)
def propose_enclosure_ir(
    contract_path: str,
    process: ProcessKind = "fdm_3d_print",
    design_name: str = "",
    overrides: dict[str, Any] | None = None,
    output_path: str = "",
) -> dict[str, Any]:
    """根据机械合约生成面向 AI 的声明式语义约束结构 IR（MCAD-IR/1 JSON），支持 3D 打印、CNC 6061-T6 与 5052 钣金工艺。"""
    try:
        contract = load_contract(contract_path)
        ir = _propose_ir(contract, process=process, design_name=design_name or None, overrides=overrides)
        saved = str(save_ir(ir, output_path)) if output_path else None
    except Exception as exc:
        raise ToolError(f"Failed to propose IR: {exc}") from exc
    return {
        "schema": ir["schema"],
        "process": ir["process"],
        "name": ir["name"],
        "output_path": saved,
        "ir": ir,
    }


@app.tool(annotations=WRITE, structured_output=True)
def build_enclosure(
    contract_path: str,
    output_dir: str,
    ir_path: str = "",
    process: ProcessKind | Literal[""] = "",
    verify: bool = True,
    include_companion_step: bool = True,
) -> dict[str, Any]:
    """用 OpenCASCADE B-Rep 内核编译声明式结构 IR，输出 STEP/STL/3MF/DXF/SVG 制造文件，执行真实工艺 DFM 审查与可选 B-Rep 装配干涉验证。"""
    try:
        contract = load_contract(contract_path)
        if ir_path:
            ir = load_ir(ir_path)
        else:
            if not process:
                raise ToolError("Provide either ir_path or process")
            ir = _propose_ir(contract, process=process)
            save_ir(ir, Path(output_dir) / "design_ir.json")
        errs = validate_ir(ir, contract)
        if errs:
            raise ToolError("MCAD-IR validation failed: " + "; ".join(errs))

        builder = _select_builder(ir["process"])
        res = builder(contract, ir, output_dir=output_dir)

        ver_report: dict[str, Any] | None = None
        if verify:
            step_override = None if include_companion_step else ""
            ver_report = _verify_assembly(
                contract,
                res["solids"],
                ir=ir,
                companion_step_path=step_override,
                output_path=Path(output_dir) / "assembly_verification.json",
                require_hardware=True,
            )
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Build failed: {exc}") from exc

    return {
        "process": res["process"],
        "dfm_passed": res["dfm"]["passed"],
        "dfm": res["dfm"],
        "metrics": res["metrics"],
        "artifacts": res["artifacts"],
        "assembly_verification": ver_report,
    }


@app.tool(annotations=READ, structured_output=True)
def audit_dfm(
    process: Literal["fdm_3d_print", "sla_3d_print", "sls_3d_print", "cnc_3axis"],
    step_path: str,
    part_name: str = "part",
    policy: dict[str, Any] | None = None,
    build_up: list[float] | None = None,
) -> dict[str, Any]:
    """对任意 STEP 实体运行独立真实几何 DFM 审查（3D 打印水密/壁厚/悬垂角/桥接 或 3 轴 CNC 内圆角/深宽比/倒扣）。"""
    try:
        sp = Path(step_path)
        if not sp.exists():
            raise ToolError(f"STEP file not found: {step_path}")
        shape = cq.importers.importStep(str(sp))
        solids = shape.solids().vals()
        if not solids:
            raise ToolError(f"No solids found in STEP file: {step_path}")
        target = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
        pol = policy or {}
        if process == "cnc_3axis":
            return audit_cnc_shape(target, part_name=part_name, policy=pol)
        up = tuple(float(x) for x in build_up) if build_up and len(build_up) == 3 else (0.0, 0.0, 1.0)
        return audit_print3d_shape(target, part_name=part_name, policy=pol, build_up=up, process=process)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"DFM audit failed: {exc}") from exc


@app.tool(annotations=WRITE, structured_output=True)
def verify_assembly(
    contract_path: str,
    enclosure_step_paths: dict[str, str],
    ir_path: str = "",
    companion_step_path: str = "",
    output_path: str = "",
) -> dict[str, Any]:
    """用 OpenCASCADE B-Rep 布尔求交验证外壳 STEP 零件与 PCB 全器件零干涉、安装孔同轴度、导热垫间隙、接口净距与 RF 避让。"""
    try:
        contract = load_contract(contract_path)
        solids: dict[str, cq.Shape] = {}
        for name, spath in enclosure_step_paths.items():
            p = Path(spath)
            if not p.exists():
                raise ToolError(f"Enclosure STEP not found for {name}: {spath}")
            imp = cq.importers.importStep(str(p))
            s_vals = imp.solids().vals()
            if not s_vals:
                raise ToolError(f"No solids in {spath}")
            solids[name] = s_vals[0] if len(s_vals) == 1 else cq.Compound.makeCompound(s_vals)
        ir = load_ir(ir_path) if ir_path else None
        return _verify_assembly(
            contract,
            solids,
            ir=ir,
            companion_step_path=companion_step_path or None,
            output_path=output_path or None,
        )
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Assembly verification failed: {exc}") from exc


@app.tool(annotations=WRITE, structured_output=True)
def build_viewer(
    contract_path: str,
    output_html: str,
    processes: list[ProcessKind] | None = None,
) -> dict[str, Any]:
    """构建自包含交互式 WebGL PBR 机电装配检视器（支持多工艺切换、透明外壳透视、爆炸图与 XYZ 剖切面）。"""
    try:
        contract = load_contract(contract_path)
        proc_list = processes or ["fdm_3d_print", "cnc_3axis", "sheet_metal"]
        titles = {
            "fdm_3d_print": "3D 打印 (PETG-CF)",
            "sla_3d_print": "SLA 光固化树脂",
            "sls_3d_print": "SLS 尼龙 PA12",
            "cnc_3axis": "CNC 铝铠甲 (6061-T6)",
            "sheet_metal": "钣金机箱 (1.0mm 5052 Al)",
        }
        bundles: dict[str, dict[str, Any]] = {}
        for pk in proc_list:
            ir = _propose_ir(contract, pk)
            res = _select_builder(pk)(contract, ir, output_dir=None)
            ver = _verify_assembly(contract, res["solids"], ir=ir)
            title = titles.get(pk, pk)
            if pk == "cnc_3axis" and len((ir.get("dfm_policy") or {}).get("machining_setups") or []) > 2:
                title = "CNC Aluminum (3+2 Axis, 6061-T6)"
            bundles[pk] = {
                "title": title,
                "material": (ir.get("material") or {}).get("name", ""),
                "solids": res["solids"],
                "metrics": res["metrics"],
                "dfm": res["dfm"],
                "verification": ver,
            }
        html_path = build_webgl_viewer(contract, bundles, output_html)
    except Exception as exc:
        raise ToolError(f"Failed to build viewer: {exc}") from exc

    return {
        "viewer_html": str(html_path.resolve()),
        "size_bytes": html_path.stat().st_size,
        "processes": list(bundles.keys()),
        "all_passed": all(b["dfm"]["passed"] and b["verification"]["passed"] for b in bundles.values()),
    }


def run() -> None:
    app.run(transport="stdio")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-MCAD stdio MCP server")
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
