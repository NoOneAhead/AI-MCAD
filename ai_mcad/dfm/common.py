"""Shared structured DFM check and report helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DfmCheck:
    rule_id: str
    name: str
    passed: bool
    measured: Any
    limit: Any
    unit: str = ""
    severity: str = "error"  # 'error' | 'warning'
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_dfm_report(process: str, part_name: str, checks: list[DfmCheck], summary: dict[str, Any] | None = None) -> dict[str, Any]:
    error_failures = [c for c in checks if not c.passed and c.severity == "error"]
    warnings = [c for c in checks if not c.passed and c.severity == "warning"]
    return {
        "process": process,
        "part_name": part_name,
        "passed": len(error_failures) == 0,
        "error_count": len(error_failures),
        "warning_count": len(warnings),
        "checks": [c.to_dict() for c in checks],
        "summary": summary or {},
    }
