"""Positive E2E and negative (adversarial) DFM tests for 3D Printing (FDM/SLA/SLS)."""

from __future__ import annotations

import cadquery as cq
import trimesh
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from ai_mcad.dfm.print3d_dfm import audit_print3d_mesh, audit_print3d_shape
from ai_mcad.geometry import make_box, shape_to_trimesh, solid_bbox_mm
from ai_mcad.ir import propose_enclosure_ir
from ai_mcad.processes.print3d import build_print3d_enclosure


def test_rpi5_print3d_positive_e2e(rpi5_contract, tmp_path):
    ir = propose_enclosure_ir(rpi5_contract, "fdm_3d_print")
    res = build_print3d_enclosure(rpi5_contract, ir, tmp_path)

    assert res["dfm"]["passed"] is True
    assert len(res["metrics"]["flush_bezel_pockets"]) == 0
    for part_name in ("bottom_shell", "top_shell"):
        prep = res["dfm"]["parts"][part_name]
        assert prep["passed"] is True
        checks = {c["rule_id"]: c for c in prep["checks"]}
        assert checks["P3D-01"]["passed"]  # watertight
        assert checks["P3D-02"]["passed"]  # wall >= 1.2 mm
        assert checks["P3D-03"]["passed"]  # overhang <= 45 deg
        assert checks["P3D-03"]["measured"]["overhang_area_mm2"] == 0.0
        assert checks["P3D-04"]["passed"]  # bridge <= 15 mm

    # Verify conformal south openings conceal PCB substrate edge (z_lo >= board_t) and have 45° beveled faces
    bt = float(rpi5_contract["board"]["thickness_mm"])
    p_by_id = {p["port_id"]: p for p in res["ports"]}
    assert p_by_id["J_USBC"]["shape"] == "stadium"
    assert p_by_id["J_USBC"]["opening_z"][0] >= bt
    assert p_by_id["J_HDMI0"]["shape"] == "trapezoid"
    assert p_by_id["J_HDMI0"]["opening_z"][0] >= bt
    assert p_by_id["J_HDMI1"]["shape"] == "trapezoid"
    assert p_by_id["J_HDMI1"]["opening_z"][0] >= bt

    def _count_45deg_south_bevels(solid: cq.Solid) -> int:
        count = 0
        exp = TopExp_Explorer(solid.wrapped, TopAbs_FACE)
        while exp.More():
            f = TopoDS.Face_s(exp.Current())
            surf = BRepAdaptor_Surface(f, True)
            if surf.GetType() == GeomAbs_Plane:
                d = surf.Plane().Axis().Direction()
                if abs(d.Y()) < 0.05 and abs(d.X()) > 0.65 and abs(d.Z()) > 0.65 and abs(abs(d.X()) - abs(d.Z())) < 0.05:
                    fbb = solid_bbox_mm(cq.Shape.cast(f))
                    if fbb["ymax"] <= 0.0 and 5.0 <= fbb["xmin"] <= 40.0:
                        count += 1
            exp.Next()
        return count

    # Bottom shell has 6 bottom 45° chamfers (2 on USB-C + 2 on HDMI0 + 2 on HDMI1)
    assert _count_45deg_south_bevels(res["solids"]["bottom_shell"]) >= 6
    # Top shell has 2 upper 45° chamfers closing the symmetric USB-C stadium octagon
    assert _count_45deg_south_bevels(res["solids"]["top_shell"]) >= 2

    # Verify exported STEP, STL, and 3MF files actually exist and reload cleanly
    for key in ("bottom_step", "top_step", "assembly_step", "bottom_stl", "top_stl", "assembly_3mf"):
        p = res["artifacts"][key]
        assert p and (tmp_path / p).exists()

    m_bot = trimesh.load(res["artifacts"]["bottom_stl"])
    m_top = trimesh.load(res["artifacts"]["top_stl"])
    assert m_bot.is_watertight and m_top.is_watertight
    scene_3mf = trimesh.load(res["artifacts"]["assembly_3mf"])
    assert len(scene_3mf.geometry) == 2


def test_print3d_dfm_rejects_thin_wall_negative():
    # Intentionally thin 0.45 mm wall box must FAIL P3D-02 (limit 1.2 mm)
    thin = make_box(0, 30, 0, 30, 0, 20).cut(make_box(0.45, 29.55, 0.45, 29.55, 2.0, 21.0))
    rep = audit_print3d_shape(thin, "thin_box", {"min_wall_thickness_mm": 1.2, "max_overhang_angle_deg": 45.0, "max_bridge_span_mm": 15.0})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["P3D-02"]["passed"] is False
    assert checks["P3D-02"]["measured"] < 0.6


def test_print3d_dfm_rejects_overhang_and_floating_ledge_negative():
    # T-shaped cantilever shelf sticking out 10 mm horizontally at Z=15 (90° unsupported overhang)
    stem = make_box(0, 6, 0, 20, 0, 20)
    shelf = make_box(6, 16, 0, 20, 15, 20)
    bad_oh = stem.fuse(shelf)
    rep = audit_print3d_shape(bad_oh, "bad_overhang", {"min_wall_thickness_mm": 1.2, "max_overhang_angle_deg": 45.0, "max_overhang_area_mm2": 1.0, "max_bridge_span_mm": 15.0})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["P3D-03"]["passed"] is False
    assert checks["P3D-03"]["measured"]["overhang_area_mm2"] > 100.0


def test_print3d_dfm_rejects_excessive_bridge_span_negative():
    # Arch with 28 mm unsupported bridge span (> 15 mm limit) must FAIL P3D-04
    outer = make_box(0, 36, 0, 12, 0, 16)
    tunnel = make_box(4, 32, -1, 13, 0, 12)  # 28 mm wide opening bridged at z=12
    arch = outer.cut(tunnel)
    rep = audit_print3d_shape(arch, "long_bridge", {"min_wall_thickness_mm": 1.2, "max_overhang_angle_deg": 45.0, "max_bridge_span_mm": 15.0})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["P3D-04"]["passed"] is False
    assert checks["P3D-04"]["measured"] >= 27.5


def test_print3d_dfm_rejects_non_watertight_mesh_negative():
    box_mesh = shape_to_trimesh(make_box(0, 10, 0, 10, 0, 10))
    # Delete 2 faces to create a non-watertight open shell
    open_mesh = trimesh.Trimesh(vertices=box_mesh.vertices, faces=box_mesh.faces[:-2], process=False)
    rep = audit_print3d_mesh(open_mesh, "open_shell", {"require_watertight": True, "min_wall_thickness_mm": 1.2})
    checks = {c["rule_id"]: c for c in rep["checks"]}
    assert rep["passed"] is False
    assert checks["P3D-01"]["passed"] is False
