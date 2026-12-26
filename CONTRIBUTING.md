# Contributing to AI-MCAD

Thank you for contributing to **AI-MCAD**. This repository follows strict **engineering honesty** and **board-agnostic generalization** principles.

## Core Engineering Principles

1. **Zero Fake Passes**: Every DFM rule, B-Rep boolean intersection check, STEP cross-verification, kinematic DFA insertion trajectory, and clearance probe must compute real geometry via OpenCASCADE / `trimesh` / `shapely`. Never weaken a gate to mask a geometric defect.
2. **Board- and Refdes-Agnostic Kernels**: Code under `ai_mcad/` must derive all geometry from the SHA256-sealed `mechanical_contract.json` and declarative `MCAD-IR/1` spec. Never hardcode board names, reference designators (such as `J_USBC` or `SW_PWR`), or fixed board coordinates inside the compiler or verifier kernels.
3. **Positive + Negative Verification**: Every new geometric feature or DFM/DFA rule should ship with both a positive test (valid geometry passes) and a negative test (deliberately injected defect is rejected).
4. **Cross-Platform Portability**: Never commit machine-specific paths, credentials, tokens, or generated `build/` artifacts.

## Development Setup

```bash
git clone https://github.com/NoOneAhead/AI-MCAD.git
cd AI-MCAD
python -m pip install -e ".[dev]"
```

If you also have [`AI-EDA`](https://github.com/NoOneAhead/AI-EDA) checked out as a sibling directory (`../AI-EDA`) or pointed to by `AIEDA_ROOT`, the full dual-board integration benchmarks and cross-board pytest suites run automatically; otherwise board-dependent tests gracefully skip while all synthetic unit tests execute cleanly.

## Running Tests

```bash
# Run full test suite
pytest -v

# On Windows with heavy OpenCASCADE runs, splitting into 2 groups is recommended:
pytest -v tests/test_assembly_verify.py tests/test_cnc.py tests/test_contract.py tests/test_drawing_2d.py
pytest -v tests/test_mcp_server.py tests/test_print3d.py tests/test_sheet_metal.py tests/test_stm32_generalization.py tests/test_viewer.py

# Lint
ruff check ai_mcad examples tests
```

## Running the End-to-End Benchmarks

```bash
python examples/rpi5_pipeline.py
python examples/stm32_industrial_pipeline.py

# Or pass an explicit AI-EDA design.json path:
python examples/rpi5_pipeline.py --design /path/to/design.json --build-dir build/custom
```

## Pull Request Checklist

- [ ] All unit and negative regression tests pass (`pytest`).
- [ ] New DFM/DFA checks include explicit negative tests proving bad geometry fails.
- [ ] No hardcoded board names, refdes, or local absolute paths added.
- [ ] `CHANGELOG.md` updated if user-facing behavior or artifacts change.
