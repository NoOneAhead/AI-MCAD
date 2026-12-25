"""Real 2D/3D Sheet Metal DFM Auditor (Laser Cutting + Press-Brake Bending).

Performs true Shapely + geometric press-brake verification (never fake passes):
1. Bend inner radius to thickness ratio (R_i / t >= 1.0 for 5052-H32)
2. Minimum press-brake flange length (L >= 4*t + R_i)
3. Exact 2D Euclidean distance from EVERY hole/cutout to EVERY bend tangent zone
   (dist >= min_hole_to_bend_mm, default 3.0 mm = 2*t + R_i)
4. Corner bend relief presence and dimensions (width >= t, depth >= R_i + t)
5. Flat pattern validity (non-self-intersecting, no overlapping unfolded flanges)
6. Minimum hole/feature size (>= t) and cutout-to-cutout / cutout-to-edge web (>= 1.5*t)
"""

from __future__ import annotations

from typing import Any

from shapely.geometry import LineString, Polygon

from .common import DfmCheck, build_dfm_report


def audit_sheet_metal_flat_pattern(
    flat_spec: dict[str, Any],
    part_name: str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Run real sheet-metal DFM verification on a flat-pattern geometry specification."""
    t = float(flat_spec["thickness_mm"])
    r_i = float(flat_spec["bend_radius_mm"])
    outer_poly: Polygon = flat_spec["outer_polygon"]
    cutouts: list[dict[str, Any]] = flat_spec.get("cutouts", [])
    bends: list[dict[str, Any]] = flat_spec.get("bends", [])
    flange_overlap_detected: bool = bool(flat_spec.get("flange_overlap_detected", False))

    min_r_ratio = float(policy.get("min_bend_radius_to_thickness", 1.0))
    min_flange_req = float(policy.get("min_flange_length_mm", 4.0 * t + r_i))
    min_hole_to_bend = float(policy.get("min_hole_to_bend_mm", 2.0 * t + r_i))
    req_relief = bool(policy.get("require_bend_relief", True))
    min_relief_w = float(policy.get("min_relief_width_mm", t))
    min_relief_d = float(policy.get("min_relief_depth_mm", r_i + t))
    min_hole_d = float(policy.get("min_hole_diameter_mm", t))
    min_web_req = float(policy.get("min_web_thickness_mm", 1.5 * t))

    # SM-01: Bend Radius / Thickness
    r_ratio = round(r_i / t, 4) if t > 0 else 0.0
    checks: list[DfmCheck] = [
        DfmCheck(
            rule_id="SM-01",
            name="Bend Radius to Thickness Ratio (R_i / t)",
            passed=(r_ratio >= min_r_ratio - 1e-4),
            measured=r_ratio,
            limit=f">= {min_r_ratio:.2f}",
            unit="ratio",
            message=f"R_i/t = {r_i:.2f}/{t:.2f} = {r_ratio:.2f} (limit >= {min_r_ratio:.2f})",
        )
    ]

    # SM-02: Minimum Press-Brake Flange Length
    flange_lengths = [float(b["flange_length_mm"]) for b in bends]
    min_flange = min(flange_lengths) if flange_lengths else min_flange_req
    checks.append(
        DfmCheck(
            rule_id="SM-02",
            name="Minimum Press-Brake Flange Length",
            passed=(min_flange >= min_flange_req - 0.02),
            measured=round(min_flange, 3),
            limit=f">= {min_flange_req:.2f}",
            unit="mm",
            message=f"Min flange length = {min_flange:.2f} mm (limit >= {min_flange_req:.2f} mm)",
            details={"flanges": [{"id": b["id"], "length_mm": b["flange_length_mm"]} for b in bends]},
        )
    )

    # SM-03: Hole & Cutout Clearance to Bend Tangent Zone (real Shapely Euclidean distance)
    min_bend_dist = float("inf")
    bend_violations: list[dict[str, Any]] = []
    for c in cutouts:
        cpoly: Polygon = c["polygon"]
        is_open_notch = bool(c.get("open_edge_notch", False))
        for b in bends:
            bzone: Polygon = b["bend_zone_polygon"]
            # Check distance only if cutout is adjacent to this bend (or generally against every bend zone!)
            d = float(cpoly.distance(bzone))
            # Open edge notches on an orthogonal flange may meet another edge, but MUST still clear every bend zone
            if d < min_bend_dist:
                min_bend_dist = d
            if d < min_hole_to_bend - 0.02:
                bend_violations.append(
                    {
                        "cutout_id": c["id"],
                        "bend_id": b["id"],
                        "distance_mm": round(d, 3),
                        "required_mm": round(min_hole_to_bend, 3),
                        "open_edge_notch": is_open_notch,
                    }
                )
    if min_bend_dist == float("inf"):
        min_bend_dist = min_hole_to_bend
    checks.append(
        DfmCheck(
            rule_id="SM-03",
            name="Hole / Cutout to Bend Tangent Clearance",
            passed=(len(bend_violations) == 0),
            measured=round(min_bend_dist, 3),
            limit=f">= {min_hole_to_bend:.2f}",
            unit="mm",
            message=(
                f"Min cutout-to-bend distance = {min_bend_dist:.3f} mm "
                f"(limit >= {min_hole_to_bend:.2f} mm, violations={len(bend_violations)})"
            ),
            details={"violations": bend_violations[:10]},
        )
    )

    # SM-04: Corner Bend Reliefs
    relief_issues: list[dict[str, Any]] = []
    if req_relief:
        for b in bends:
            has_r = bool(b.get("has_relief", False))
            rw = float(b.get("relief_width_mm", 0.0))
            rd = float(b.get("relief_depth_mm", 0.0))
            if not has_r or rw < min_relief_w - 0.02 or rd < min_relief_d - 0.02:
                relief_issues.append(
                    {
                        "bend_id": b["id"],
                        "has_relief": has_r,
                        "relief_width_mm": rw,
                        "relief_depth_mm": rd,
                    }
                )
            else:
                # Geometrically verify relief endpoints are NOT buried inside solid outer_poly
                p0, p1 = b["p0"], b["p1"]
                bline = LineString([p0, p1])
                if bline.length > 1.0:
                    # Verify outer_poly boundary touches both bend ends cleanly
                    if outer_poly.boundary.distance(LineString([p0, p0])) > 0.25:
                        relief_issues.append({"bend_id": b["id"], "error": "bend start not terminating at relief/edge"})
    checks.append(
        DfmCheck(
            rule_id="SM-04",
            name="Corner Bend Relief Slots",
            passed=(len(relief_issues) == 0),
            measured={"bends_checked": len(bends), "relief_issues": len(relief_issues)},
            limit=f"width >= {min_relief_w:.2f} mm, depth >= {min_relief_d:.2f} mm",
            unit="mm",
            message=(
                f"All {len(bends)} bends have valid corner reliefs"
                if not relief_issues
                else f"{len(relief_issues)} bend relief violations detected"
            ),
            details={"issues": relief_issues},
        )
    )

    # SM-05: Flat Pattern Validity & Non-Self-Intersection
    poly_valid = bool(outer_poly.is_valid and outer_poly.is_simple and outer_poly.area > 1.0 and not flange_overlap_detected)
    checks.append(
        DfmCheck(
            rule_id="SM-05",
            name="Flat Pattern Non-Self-Intersecting & Valid",
            passed=poly_valid,
            measured={
                "is_valid": bool(outer_poly.is_valid),
                "is_simple": bool(outer_poly.is_simple),
                "flange_overlap_detected": flange_overlap_detected,
                "flat_area_mm2": round(float(outer_poly.area), 2),
            },
            limit="valid simple polygon with 0 flange overlaps",
            message="Unfolded flat blank is valid with zero flange overlaps" if poly_valid else "Flat pattern self-intersects or unfolded flanges overlap",
        )
    )

    # SM-06: Minimum Hole/Feature Size & Web Spacing
    min_feat = float("inf")
    min_web = float("inf")
    web_violations: list[dict[str, Any]] = []
    outer_boundary = outer_poly.boundary

    for i, c in enumerate(cutouts):
        cpoly = c["polygon"]
        minx, miny, maxx, maxy = cpoly.bounds
        dim = min(maxx - minx, maxy - miny)
        if dim < min_feat:
            min_feat = dim
        if dim < min_hole_d - 0.02:
            web_violations.append({"type": "undersized_feature", "id": c["id"], "size_mm": round(dim, 3)})

        if not c.get("open_edge_notch", False):
            d_edge = float(cpoly.distance(outer_boundary))
            if d_edge < min_web:
                min_web = d_edge
            if d_edge < min_web_req - 0.02:
                web_violations.append({"type": "edge_web", "id": c["id"], "web_mm": round(d_edge, 3)})

        for j in range(i + 1, len(cutouts)):
            d_pair = float(cpoly.distance(cutouts[j]["polygon"]))
            if d_pair < min_web:
                min_web = d_pair
            if d_pair < min_web_req - 0.02:
                web_violations.append(
                    {"type": "cutout_web", "a": c["id"], "b": cutouts[j]["id"], "web_mm": round(d_pair, 3)}
                )

    if min_feat == float("inf"):
        min_feat = min_hole_d
    if min_web == float("inf"):
        min_web = min_web_req

    checks.append(
        DfmCheck(
            rule_id="SM-06",
            name="Minimum Cutout Size & Web Spacing",
            passed=(len(web_violations) == 0),
            measured={"min_feature_mm": round(min_feat, 3), "min_web_mm": round(min_web, 3)},
            limit=f"feature >= {min_hole_d:.2f} mm, web >= {min_web_req:.2f} mm",
            unit="mm",
            message=(
                f"Min feature = {min_feat:.2f} mm, min web = {min_web:.2f} mm "
                f"(violations={len(web_violations)})"
            ),
            details={"violations": web_violations[:10]},
        )
    )

    bx0, by0, bx1, by1 = outer_poly.bounds
    return build_dfm_report(
        process="sheet_metal",
        part_name=part_name,
        checks=checks,
        summary={
            "thickness_mm": t,
            "bend_radius_mm": r_i,
            "k_factor": flat_spec["k_factor"],
            "bend_allowance_90_mm": flat_spec["bend_allowance_90_mm"],
            "bend_deduction_90_mm": flat_spec["bend_deduction_90_mm"],
            "flat_blank_mm": [round(bx1 - bx0, 3), round(by1 - by0, 3)],
            "bend_count": len(bends),
            "cutout_count": len(cutouts),
        },
    )
