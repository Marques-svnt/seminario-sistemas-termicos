"""Unit and property-based tests for OpenFOAM 2D extraction and 0D-CFD cross-validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandera.errors as pa_errors
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from analysis.extract_cfd_validation import (
    BlockMeshMetadata,
    CrossValidationSummary,
    ResidualHistoryModel,
    extract_and_export_cfd_validation,
    parse_block_mesh_dict,
    parse_openfoam_scalar_list,
    parse_openfoam_vector_list,
    parse_solver_residuals,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OF_ROOT = REPO_ROOT / "openfoam" / "evaporator_channel_2d"
CFD_JSON = REPO_ROOT / "presentation" / "public" / "data" / "cfd_validation.json"
RES_JSON = REPO_ROOT / "presentation" / "public" / "data" / "residuals.json"


def test_parse_block_mesh_dict_coarse_and_fine() -> None:
    """Verify blockMeshDict parser extracts exact nx, ny, L, H, and zSpan on both meshes."""
    coarse_meta = parse_block_mesh_dict(OF_ROOT / "mesh_coarse_140x30" / "system" / "blockMeshDict")
    fine_meta = parse_block_mesh_dict(OF_ROOT / "mesh_fine_280x60" / "system" / "blockMeshDict")

    assert coarse_meta.nx == 140
    assert coarse_meta.ny == 30
    assert coarse_meta.n_cells == 4200
    assert coarse_meta.L_m == pytest.approx(0.35)
    assert coarse_meta.H_m == pytest.approx(0.004)
    assert coarse_meta.z_span_m == pytest.approx(0.01)

    assert fine_meta.nx == 280
    assert fine_meta.ny == 60
    assert fine_meta.n_cells == 16800
    assert fine_meta.n_cells == 4 * coarse_meta.n_cells


def test_parse_solver_residuals_converged() -> None:
    """Verify real OpenFOAM solver logs parse cleanly and converge below 1e-5."""
    for dir_name in ("mesh_coarse_140x30", "mesh_fine_280x60"):
        df = parse_solver_residuals(OF_ROOT / dir_name / "log.buoyantSimpleFoam")
        assert len(df) >= 50
        assert df["iteration"].is_monotonic_increasing
        for field in ("Ux", "Uy", "p_rgh", "h"):
            assert float(df[field].iloc[-1]) < 1e-5


def test_pydantic_and_pandera_reject_invalid_inputs() -> None:
    """Verify runtime schema contracts reject non-converged or physically invalid inputs."""
    with pytest.raises(ValidationError):
        BlockMeshMetadata(nx=140, ny=30, n_cells=100, L_m=0.35, H_m=0.004, z_span_m=0.01)

    with pytest.raises(ValidationError):
        ResidualHistoryModel(
            nx=10,
            ny=10,
            n_cells=100,
            iterations=list(range(1, 11)),
            Ux=[1e-2] * 10,
            Uy=[1e-6] * 10,
            p_rgh=[1e-6] * 10,
            h=[1e-6] * 10,
        )

    with pytest.raises(ValidationError):
        CrossValidationSummary(
            Q_0D_W=7926.5,
            Q_wall_CFD_W=7926.5,
            Q_ent_CFD_W=7924.0,
            eps_Q_pct=0.03,
            eps_wall_pct=0.0,
            T_out_0D_K=286.03,
            T_out_CFD_K=286.50,
            DeltaT_out_K=0.47,
            T_wall_min_C=-4.4,
            frost_risk=True,
            second_law_consistent=True,
        )


def test_parse_openfoam_scalar_list_rejects_bad_length(tmp_path: Path) -> None:
    """Verify scalar list parser raises ValueError on length mismatch."""
    bad_text = "value nonuniform List<scalar> 3 ( 1.0 2.0 );"
    with pytest.raises(ValueError, match="length mismatch"):
        parse_openfoam_scalar_list(bad_text)

    bad_log = tmp_path / "log.buoyantSimpleFoam"
    bad_log.write_text("Time = 1\nSolving for Ux, Initial residual = 0.0\n", encoding="utf-8")
    with pytest.raises((ValueError, pa_errors.SchemaError)):
        parse_solver_residuals(bad_log)


@given(
    values=st.lists(
        st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=50,
    )
)
@settings(max_examples=40)
def test_property_scalar_list_roundtrip(values: list[float]) -> None:
    """Property: OpenFOAM scalar list parser recovers arbitrary finite float lists."""
    body = "\n".join(f"{v:.12g}" for v in values)
    block = f"internalField nonuniform List<scalar>\n{len(values)}\n(\n{body}\n)\n;"
    parsed = parse_openfoam_scalar_list(block)
    assert parsed.shape == (len(values),)
    for actual, expected in zip(parsed.tolist(), values, strict=True):
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-11)


@given(
    rows=st.lists(
        st.tuples(
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=30,
    )
)
@settings(max_examples=40)
def test_property_vector_list_roundtrip(rows: list[tuple[float, float, float]]) -> None:
    """Property: OpenFOAM vector list parser recovers arbitrary (N, 3) vector arrays."""
    body = "\n".join(f"({x:.12g} {y:.12g} {z:.12g})" for x, y, z in rows)
    block = f"internalField nonuniform List<vector>\n{len(rows)}\n(\n{body}\n)\n;"
    parsed = parse_openfoam_vector_list(block)
    assert parsed.shape == (len(rows), 3)
    for actual_row, expected_row in zip(parsed.tolist(), rows, strict=True):
        for a, e in zip(actual_row, expected_row, strict=True):
            assert math.isclose(a, e, rel_tol=1e-9, abs_tol=1e-11)


def test_exported_cfd_validation_and_residuals_contracts() -> None:
    """Verify exported JSON files match all acceptance criteria and physical invariants."""
    cfd_dict, res_dict = extract_and_export_cfd_validation(repo_root=REPO_ROOT)

    assert CFD_JSON.is_file()
    assert RES_JSON.is_file()
    assert json.loads(CFD_JSON.read_text(encoding="utf-8")) == cfd_dict
    assert json.loads(RES_JSON.read_text(encoding="utf-8")) == res_dict

    cv = cfd_dict["cross_validation"]
    assert cv["eps_Q_pct"] < 1.0
    assert cv["eps_wall_pct"] < 0.1
    assert abs(cv["DeltaT_out_K"]) < 0.2
    assert -10.0 < cv["T_wall_min_C"] < 0.0
    assert cv["frost_risk"] is True
    assert cv["second_law_consistent"] is True

    mi = cfd_dict["mesh_independence"]
    assert mi["rel_diff_T_out_pct"] < 2.0
    assert mi["rel_diff_Q_ent_pct"] < 2.0
    assert mi["rel_diff_T_wall_min_pct"] < 5.0

    # Physical axial cooling monotonicity and laminar Poiseuille outlet peak ~ 1.5 * U_in
    profiles = cfd_dict["profiles"]
    t_bulk = profiles["T_bulk_C"]
    assert t_bulk[0] > t_bulk[-1]
    assert all(t_bulk[i] >= t_bulk[i + 1] - 1e-3 for i in range(len(t_bulk) - 1))

    u_max = max(profiles["U_outlet_y_m_s"])
    assert u_max == pytest.approx(2.70, abs=0.05)
