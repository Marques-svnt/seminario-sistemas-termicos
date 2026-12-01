"""OpenFOAM 2D post-processing extractor and 0D-vs-CFD cross-validation module.

Parses genuine OpenFOAM v2512 solver logs, blockMeshDict geometry/mesh metadata,
functionObject outputs (wallHeatFlux, surfaceFieldValue, sampleDict), and ASCII
volume/boundary fields (C, V, T, U) across coarse (140x30) and fine (280x60) meshes.
Enforces runtime data contracts via Pydantic v2 and Pandera, then exports
presentation/public/data/residuals.json and presentation/public/data/cfd_validation.json.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame, Series
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

KELVIN_OFFSET = 273.15
SOLVER_FIELDS: tuple[str, ...] = ("Ux", "Uy", "p_rgh", "h")


# ---------------------------------------------------------------------------
# Pandera DataFrame Contracts
# ---------------------------------------------------------------------------


class ResidualsTableSchema(pa.DataFrameModel):
    """Validated per-iteration OpenFOAM residual history."""

    iteration: Series[int] = pa.Field(ge=1)
    Ux: Series[float] = pa.Field(gt=0.0)
    Uy: Series[float] = pa.Field(gt=0.0)
    p_rgh: Series[float] = pa.Field(gt=0.0)
    h: Series[float] = pa.Field(gt=0.0)

    class Config:
        """Pandera schema configuration."""

        strict = True


class AxialProfileSchema(pa.DataFrameModel):
    """Validated axial wall and mass-flux-weighted bulk temperature profile."""

    axial_x_m: Series[float] = pa.Field(ge=0.0)
    T_wall_C: Series[float] = pa.Field(ge=-50.0, le=100.0)
    T_bulk_C: Series[float] = pa.Field(ge=-50.0, le=100.0)

    class Config:
        """Pandera schema configuration."""

        strict = True


class OutletProfileSchema(pa.DataFrameModel):
    """Validated cross-channel outlet velocity and temperature profile."""

    outlet_y_mm: Series[float] = pa.Field(ge=0.0)
    T_outlet_y_C: Series[float] = pa.Field(ge=-50.0, le=100.0)
    U_outlet_y_m_s: Series[float] = pa.Field(ge=0.0)

    class Config:
        """Pandera schema configuration."""

        strict = True


# ---------------------------------------------------------------------------
# Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class BlockMeshMetadata(BaseModel):
    """Parsed geometry and cell count metadata from OpenFOAM blockMeshDict."""

    nx: int = Field(gt=0, description="Number of axial cells.")
    ny: int = Field(gt=0, description="Number of wall-normal cells.")
    n_cells: int = Field(gt=0, description="Total 2D cells (nx * ny).")
    L_m: float = Field(gt=0.0, description="Channel length in meters.")
    H_m: float = Field(gt=0.0, description="Channel height in meters.")
    z_span_m: float = Field(gt=0.0, description="Mesh spanwise z thickness in meters.")

    @model_validator(mode="after")
    def validate_cell_count(self) -> BlockMeshMetadata:
        """Verify n_cells equals nx * ny."""
        if self.n_cells != self.nx * self.ny:
            raise ValueError(f"n_cells ({self.n_cells}) != nx * ny ({self.nx * self.ny}).")
        return self


class ResidualHistoryModel(BaseModel):
    """Validated per-iteration solver residual history for one mesh."""

    nx: int = Field(gt=0)
    ny: int = Field(gt=0)
    n_cells: int = Field(gt=0)
    iterations: list[int] = Field(min_length=10)
    Ux: list[float] = Field(min_length=10)
    Uy: list[float] = Field(min_length=10)
    p_rgh: list[float] = Field(min_length=10)
    h: list[float] = Field(min_length=10)

    @model_validator(mode="after")
    def validate_convergence_and_lengths(self) -> ResidualHistoryModel:
        """Verify array lengths match, iterations strictly increase, and residuals < 1e-5."""
        n = len(self.iterations)
        if self.iterations != sorted(self.iterations) or len(set(self.iterations)) != n:
            raise ValueError("Iteration indices must be strictly increasing.")
        for field in SOLVER_FIELDS:
            series: list[float] = getattr(self, field)
            if len(series) != n:
                raise ValueError(f"Length mismatch for residual field {field}.")
            if any((not math.isfinite(val)) or val <= 0.0 for val in series):
                raise ValueError(f"Non-finite or non-positive residual in {field}.")
            if series[-1] >= 1e-5:
                raise ValueError(f"Residual {field} failed convergence < 1e-5: {series[-1]}.")
        return self


class MeshValidationSummary(BaseModel):
    """Validated quantitative summary for one OpenFOAM mesh level."""

    nx: int = Field(gt=0)
    ny: int = Field(gt=0)
    n_cells: int = Field(gt=0)
    latest_time: int = Field(gt=0)
    final_residuals: dict[str, float]
    T_in_bulk_K: float = Field(gt=0.0)
    T_out_bulk_K: float = Field(gt=0.0)
    T_out_bulk_C: float
    T_wall_min_K: float = Field(gt=0.0)
    T_wall_min_C: float
    m_dot_ch_kg_s: float = Field(gt=0.0)
    Q_wall_total_W: float = Field(gt=0.0)
    Q_ent_total_W: float = Field(gt=0.0)
    DeltaP_Pa: float = Field(gt=0.0)


class CrossValidationSummary(BaseModel):
    """0D vs. fine-mesh OpenFOAM 2D cross-validation metrics."""

    Q_0D_W: float = Field(gt=0.0)
    Q_wall_CFD_W: float = Field(gt=0.0)
    Q_ent_CFD_W: float = Field(gt=0.0)
    eps_Q_pct: float = Field(ge=0.0, lt=1.0)
    eps_wall_pct: float = Field(ge=0.0, lt=1.0)
    T_out_0D_K: float = Field(gt=0.0)
    T_out_CFD_K: float = Field(gt=0.0)
    DeltaT_out_K: float
    T_wall_min_C: float
    frost_risk: bool
    second_law_consistent: bool

    @model_validator(mode="after")
    def validate_acceptance_bounds(self) -> CrossValidationSummary:
        """Verify |DeltaT_out_K| < 0.2 K, frost risk, and 2nd-Law consistency."""
        if abs(self.DeltaT_out_K) >= 0.2:
            raise ValueError(f"|DeltaT_out_K| >= 0.2 K: {self.DeltaT_out_K:.4f}")
        if self.T_wall_min_C >= 0.0 or not self.frost_risk:
            raise ValueError(f"Expected frost risk with T_wall_min_C < 0, got {self.T_wall_min_C}")
        if not self.second_law_consistent:
            raise ValueError("Second Law temperature ordering violated.")
        return self


class MeshIndependenceSummary(BaseModel):
    """Coarse-to-fine mesh independence metrics (%)."""

    rel_diff_T_out_pct: float = Field(ge=0.0)
    rel_diff_Q_ent_pct: float = Field(ge=0.0)
    rel_diff_T_wall_min_pct: float = Field(ge=0.0)
    rel_diff_DeltaP_pct: float = Field(ge=0.0)


class ProfilesSummary(BaseModel):
    """Fine-mesh axial and cross-channel outlet profiles."""

    axial_x_m: list[float] = Field(min_length=10)
    T_wall_C: list[float] = Field(min_length=10)
    T_bulk_C: list[float] = Field(min_length=10)
    outlet_y_mm: list[float] = Field(min_length=10)
    T_outlet_y_C: list[float] = Field(min_length=10)
    U_outlet_y_m_s: list[float] = Field(min_length=10)


class CFDValidationPayload(BaseModel):
    """Top-level cfd_validation.json contract."""

    meshes: dict[str, MeshValidationSummary]
    cross_validation: CrossValidationSummary
    mesh_independence: MeshIndependenceSummary
    profiles: ProfilesSummary


# ---------------------------------------------------------------------------
# OpenFOAM Parsers
# ---------------------------------------------------------------------------


def parse_block_mesh_dict(block_mesh_path: Path) -> BlockMeshMetadata:
    """Parses nx, ny, L, H, and zSpan from OpenFOAM system/blockMeshDict.

    Args:
        block_mesh_path: Path to ``system/blockMeshDict``.

    Returns:
        Validated BlockMeshMetadata instance.

    Raises:
        FileNotFoundError: If ``blockMeshDict`` does not exist.
        ValueError: If required scalar entries cannot be parsed.
    """
    if not block_mesh_path.is_file():
        raise FileNotFoundError(f"Missing blockMeshDict: {block_mesh_path}")
    text = block_mesh_path.read_text(encoding="utf-8")

    def _extract_num(key: str) -> float:
        """Extracts a single numeric dictionary variable by key name."""
        match = re.search(rf"^\s*{re.escape(key)}\s+([0-9eE.+\-]+)\s*;", text, flags=re.MULTILINE)
        if not match:
            raise ValueError(f"Key '{key}' not found in {block_mesh_path}")
        return float(match.group(1))

    nx = int(round(_extract_num("nx")))
    ny = int(round(_extract_num("ny")))
    l_m = _extract_num("L")
    h_m = _extract_num("H")
    z_span_m = _extract_num("zSpan")
    return BlockMeshMetadata(
        nx=nx,
        ny=ny,
        n_cells=nx * ny,
        L_m=l_m,
        H_m=h_m,
        z_span_m=z_span_m,
    )


@pa.check_types
def parse_solver_residuals(log_path: Path) -> DataFrame[ResidualsTableSchema]:
    """Parses per-iteration initial residuals from an OpenFOAM buoyantSimpleFoam log.

    Args:
        log_path: Path to ``log.buoyantSimpleFoam``.

    Returns:
        Pandera-validated DataFrame with columns ``iteration, Ux, Uy, p_rgh, h``.

    Raises:
        FileNotFoundError: If log file does not exist.
        ValueError: If solver did not complete cleanly or residuals are incomplete.
    """
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing OpenFOAM solver log: {log_path}")

    raw_text = log_path.read_text(encoding="utf-8", errors="replace")
    if "ExecutionTime" not in raw_text or "End" not in raw_text:
        raise ValueError(f"OpenFOAM log did not reach normal completion: {log_path}")

    time_re = re.compile(r"^Time\s*=\s*(\d+)\s*$")
    res_re = re.compile(
        r"Solving for\s+([A-Za-z0-9_]+),\s+Initial residual\s*=\s*([0-9eE.+\-]+),\s+"
        r"Final residual\s*=\s*([0-9eE.+\-]+)"
    )

    records: list[dict[str, float | int]] = []
    current_iter: int | None = None
    current_vals: dict[str, float] = {}

    for line in raw_text.splitlines():
        t_match = time_re.match(line.strip())
        if t_match:
            if current_iter is not None and all(f in current_vals for f in SOLVER_FIELDS):
                records.append({"iteration": current_iter, **current_vals})
            current_iter = int(t_match.group(1))
            current_vals = {}
            continue

        r_match = res_re.search(line)
        if r_match and current_iter is not None:
            field_name, init_res, _final_res = r_match.groups()
            if field_name in SOLVER_FIELDS:
                current_vals[field_name] = float(init_res)

    if current_iter is not None and all(f in current_vals for f in SOLVER_FIELDS):
        records.append({"iteration": current_iter, **current_vals})

    if len(records) < 10:
        raise ValueError(f"Too few complete residual iterations ({len(records)}) in {log_path}")

    df = pd.DataFrame(records)[["iteration", *SOLVER_FIELDS]]
    df["iteration"] = df["iteration"].astype(int)
    for field in SOLVER_FIELDS:
        df[field] = df[field].astype(float)
    return df


def _latest_numeric_subdir(parent_dir: Path) -> Path:
    """Returns the numeric subdirectory with the largest integer/float timestamp."""
    if not parent_dir.is_dir():
        raise FileNotFoundError(f"Missing directory: {parent_dir}")
    numeric_dirs: list[tuple[float, Path]] = []
    for child in parent_dir.iterdir():
        if child.is_dir():
            try:
                numeric_dirs.append((float(child.name), child))
            except ValueError:
                continue
    if not numeric_dirs:
        raise ValueError(f"No numeric time directories found under {parent_dir}")
    numeric_dirs.sort(key=lambda item: item[0])
    return numeric_dirs[-1][1]


def _read_last_dat_tokens(dat_path: Path) -> list[str]:
    """Reads non-empty data tokens from the final non-comment line of a .dat file."""
    if not dat_path.is_file():
        raise FileNotFoundError(f"Missing postProcessing .dat file: {dat_path}")
    data_lines = [
        line.strip()
        for line in dat_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not data_lines:
        raise ValueError(f"No numeric rows found in {dat_path}")
    return data_lines[-1].split()


def parse_postprocessing_metrics(
    case_dir: Path,
    mesh_meta: BlockMeshMetadata,
    n_channels: int,
    w_physical_m: float,
    cp_j_kgk: float,
) -> dict[str, Any]:
    """Extracts integral wall flux, bulk temperatures, mass flow, pressure drop, and min wall T.

    Args:
        case_dir: Path to an OpenFOAM mesh run directory.
        mesh_meta: Parsed blockMeshDict geometry metadata.
        n_channels: Number of parallel evaporator channels in the full bank.
        w_physical_m: Physical spanwise channel width in meters.
        cp_j_kgk: Constant air specific heat in J/(kg*K).

    Returns:
        Dictionary with physical single-channel and total-bank metrics.
    """
    pp_dir = case_dir / "postProcessing"
    span_scale = w_physical_m / mesh_meta.z_span_m

    whf_tokens = _read_last_dat_tokens(
        _latest_numeric_subdir(pp_dir / "wallHeatFlux") / "wallHeatFlux.dat"
    )
    q_wall_integral_raw = float(whf_tokens[-1])
    q_wall_total_w = abs(q_wall_integral_raw) * span_scale * n_channels

    t_in_bulk_k = float(
        _read_last_dat_tokens(
            _latest_numeric_subdir(pp_dir / "inletBulkT") / "surfaceFieldValue.dat"
        )[-1]
    )
    t_out_bulk_k = float(
        _read_last_dat_tokens(
            _latest_numeric_subdir(pp_dir / "outletBulkT") / "surfaceFieldValue.dat"
        )[-1]
    )
    m_dot_raw = abs(
        float(
            _read_last_dat_tokens(
                _latest_numeric_subdir(pp_dir / "outletMassFlow") / "surfaceFieldValue.dat"
            )[-1]
        )
    )
    m_dot_ch_kg_s = m_dot_raw * span_scale

    p_in_pa = float(
        _read_last_dat_tokens(
            _latest_numeric_subdir(pp_dir / "inletPressure") / "surfaceFieldValue.dat"
        )[-1]
    )
    p_out_pa = float(
        _read_last_dat_tokens(
            _latest_numeric_subdir(pp_dir / "outletPressure") / "surfaceFieldValue.dat"
        )[-1]
    )
    t_wall_min_k = float(
        _read_last_dat_tokens(
            _latest_numeric_subdir(pp_dir / "bottomWallMinT") / "surfaceFieldValue.dat"
        )[-1]
    )

    q_ent_1ch_w = m_dot_ch_kg_s * cp_j_kgk * (t_in_bulk_k - t_out_bulk_k)
    q_ent_total_w = q_ent_1ch_w * n_channels
    delta_p_pa = p_in_pa - p_out_pa

    return {
        "T_in_bulk_K": t_in_bulk_k,
        "T_out_bulk_K": t_out_bulk_k,
        "T_out_bulk_C": t_out_bulk_k - KELVIN_OFFSET,
        "T_wall_min_K": t_wall_min_k,
        "T_wall_min_C": t_wall_min_k - KELVIN_OFFSET,
        "m_dot_ch_kg_s": m_dot_ch_kg_s,
        "Q_wall_total_W": q_wall_total_w,
        "Q_ent_total_W": q_ent_total_w,
        "DeltaP_Pa": delta_p_pa,
    }


def parse_openfoam_scalar_list(text_block: str) -> np.ndarray:
    """Parses an OpenFOAM ASCII ``nonuniform List<scalar>`` block into a 1D float array.

    Args:
        text_block: Substring starting at or before ``nonuniform List<scalar>``.

    Returns:
        1D NumPy float64 array of parsed scalar values.

    Raises:
        ValueError: If the list header or element count does not match.
    """
    match = re.search(
        r"nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)",
        text_block,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("Could not locate nonuniform List<scalar> block.")
    expected_len = int(match.group(1))
    arr = np.fromstring(match.group(2), sep=" ", dtype=np.float64)
    if arr.size != expected_len:
        raise ValueError(f"Scalar list length mismatch: expected {expected_len}, got {arr.size}.")
    return arr


def parse_openfoam_vector_list(text_block: str) -> np.ndarray:
    """Parses an OpenFOAM ASCII ``nonuniform List<vector>`` block into an (N, 3) array.

    Args:
        text_block: Substring starting at or before ``nonuniform List<vector>``.

    Returns:
        NumPy float64 array of shape ``(N, 3)``.

    Raises:
        ValueError: If the vector list header or element count does not match.
    """
    match = re.search(
        r"nonuniform\s+List<vector>\s*(\d+)\s*\((.*)\)\s*;",
        text_block,
        flags=re.DOTALL,
    )
    if not match:
        # Fallback for boundary blocks where closing parenthesis may precede ';' with whitespace
        match = re.search(
            r"nonuniform\s+List<vector>\s*(\d+)\s*\((.*?)\)\s*\n\s*\)",
            text_block,
            flags=re.DOTALL,
        )
    if not match:
        raise ValueError("Could not locate nonuniform List<vector> block.")
    expected_len = int(match.group(1))
    cleaned = match.group(2).replace("(", " ").replace(")", " ")
    flat = np.fromstring(cleaned, sep=" ", dtype=np.float64)
    if flat.size != expected_len * 3:
        raise ValueError(
            f"Vector list length mismatch: expected {expected_len * 3}, got {flat.size}."
        )
    return flat.reshape((expected_len, 3))


def _extract_patch_block(field_text: str, patch_name: str) -> str:
    """Extracts the boundaryField sub-dictionary text for a named patch."""
    marker = re.search(rf"\b{re.escape(patch_name)}\s*\{{", field_text)
    if not marker:
        raise ValueError(f"Patch '{patch_name}' not found in OpenFOAM field file.")
    start = marker.end()
    depth = 1
    idx = start
    while idx < len(field_text) and depth > 0:
        ch = field_text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        raise ValueError(f"Unbalanced braces while parsing patch '{patch_name}'.")
    return field_text[start : idx - 1]


@pa.check_types
def extract_axial_profiles(
    case_dir: Path,
    latest_time: int,
    mesh_meta: BlockMeshMetadata,
) -> DataFrame[AxialProfileSchema]:
    """Computes genuine axial wall temperature and bulk temperature profiles from 2D fields.

    Reads ASCII OpenFOAM ``C`` (cell centres), ``V`` (cell volumes), ``U``, and ``T``
    at ``latest_time``, reshapes onto the structured ``(ny, nx)`` grid, extracts the exact
    ``bottomWall`` patch temperature distribution, and integrates mass-flux-weighted bulk
    temperature at every axial station ``x_i``.

    Args:
        case_dir: Path to fine-mesh OpenFOAM directory.
        latest_time: Converged iteration directory name.
        mesh_meta: Parsed blockMeshDict metadata.

    Returns:
        Pandera-validated DataFrame matching AxialProfileSchema.
    """
    time_dir = case_dir / str(latest_time)
    c_text = (time_dir / "C").read_text(encoding="utf-8")
    v_text = (time_dir / "V").read_text(encoding="utf-8")
    t_text = (time_dir / "T").read_text(encoding="utf-8")
    u_text = (time_dir / "U").read_text(encoding="utf-8")

    internal_c = c_text.split("boundaryField", maxsplit=1)[0]
    internal_v = v_text.split("boundaryField", maxsplit=1)[0]
    internal_t = t_text.split("boundaryField", maxsplit=1)[0]
    internal_u = u_text.split("boundaryField", maxsplit=1)[0]

    coords = parse_openfoam_vector_list(internal_c)
    volumes = parse_openfoam_scalar_list(internal_v)
    temp_k = parse_openfoam_scalar_list(internal_t)
    vel = parse_openfoam_vector_list(internal_u)

    nx, ny = mesh_meta.nx, mesh_meta.ny
    if coords.shape[0] != nx * ny:
        raise ValueError(f"Expected {nx * ny} cells in {time_dir}, got {coords.shape[0]}.")

    # Sort cells cleanly by (y, x) so axial columns align regardless of blockMesh ordering
    order = np.lexsort((coords[:, 0], coords[:, 1]))
    x_grid = coords[order, 0].reshape((ny, nx))
    v_grid = volumes[order].reshape((ny, nx))
    t_grid = temp_k[order].reshape((ny, nx))
    ux_grid = vel[order, 0].reshape((ny, nx))

    axial_x = x_grid[0, :]
    weights = v_grid * np.maximum(ux_grid, 0.0)
    denom = np.sum(weights, axis=0)
    if np.any(denom <= 0.0):
        raise ValueError(
            "Non-positive axial mass flux weight encountered during bulk T integration."
        )
    t_bulk_c = (np.sum(weights * t_grid, axis=0) / denom) - KELVIN_OFFSET

    bottom_block = _extract_patch_block(t_text, "bottomWall")
    t_wall_k = parse_openfoam_scalar_list(bottom_block)
    if t_wall_k.size != nx:
        raise ValueError(f"Expected {nx} bottomWall faces, got {t_wall_k.size}.")
    t_wall_c = t_wall_k - KELVIN_OFFSET

    df = pd.DataFrame(
        {
            "axial_x_m": axial_x.astype(float),
            "T_wall_C": t_wall_c.astype(float),
            "T_bulk_C": t_bulk_c.astype(float),
        }
    )
    return df


@pa.check_types
def extract_outlet_profile(case_dir: Path, latest_time: int) -> DataFrame[OutletProfileSchema]:
    """Reads OpenFOAM sampleDict outlet vertical line profile (T and U vs y).

    Args:
        case_dir: Path to fine-mesh OpenFOAM directory.
        latest_time: Converged iteration directory name.

    Returns:
        Pandera-validated DataFrame matching OutletProfileSchema.
    """
    xy_path = (
        case_dir / "postProcessing" / "sampleDict" / str(latest_time) / "outletProfile_T_p_rgh_U.xy"
    )
    if not xy_path.is_file():
        raise FileNotFoundError(f"Missing sampled outlet profile: {xy_path}")

    raw = np.loadtxt(xy_path, comments="#", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"Unexpected column count in {xy_path}: shape={raw.shape}")

    y_mm = raw[:, 0] * 1000.0
    t_c = raw[:, 1] - KELVIN_OFFSET
    u_mag = np.sqrt(raw[:, 3] ** 2 + raw[:, 4] ** 2 + raw[:, 5] ** 2)

    df = pd.DataFrame(
        {
            "outlet_y_mm": y_mm.astype(float),
            "T_outlet_y_C": t_c.astype(float),
            "U_outlet_y_m_s": u_mag.astype(float),
        }
    )
    return df


# ---------------------------------------------------------------------------
# Pipeline Orchestration
# ---------------------------------------------------------------------------


def extract_and_export_cfd_validation(
    repo_root: Path,
    cycle_0d_path: Path | None = None,
    openfoam_root: Path | None = None,
    cfd_out_path: Path | None = None,
    residuals_out_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extracts coarse/fine OpenFOAM results, validates contracts, and writes JSON outputs.

    Args:
        repo_root: Repository root directory.
        cycle_0d_path: Optional override path for ``cycle_0d.json``.
        openfoam_root: Optional override path for ``openfoam/evaporator_channel_2d``.
        cfd_out_path: Optional output path for ``cfd_validation.json``.
        residuals_out_path: Optional output path for ``residuals.json``.

    Returns:
        Tuple of ``(cfd_validation_dict, residuals_dict)``.
    """
    c0d_file = cycle_0d_path or (repo_root / "presentation" / "public" / "data" / "cycle_0d.json")
    of_root = openfoam_root or (repo_root / "openfoam" / "evaporator_channel_2d")
    cfd_file = cfd_out_path or (
        repo_root / "presentation" / "public" / "data" / "cfd_validation.json"
    )
    res_file = residuals_out_path or (
        repo_root / "presentation" / "public" / "data" / "residuals.json"
    )

    cycle_0d = json.loads(c0d_file.read_text(encoding="utf-8"))
    perf_0d = cycle_0d["performance"]
    coupling_0d = cycle_0d["coupling_2d"]
    t_evap_4_c = float(cycle_0d["states"]["4"]["T_C"])

    q_0d_w = float(perf_0d["Q_dot_L_kW"]) * 1000.0
    t_out_0d_k = float(coupling_0d["T_out_0D_K"])
    n_channels = int(coupling_0d["N_channels"])
    w_physical_m = float(coupling_0d["W_m"])
    cp_j_kgk = float(coupling_0d["cp_J_kgK"])

    mesh_specs: tuple[tuple[str, str], ...] = (
        ("coarse_140x30", "mesh_coarse_140x30"),
        ("fine_280x60", "mesh_fine_280x60"),
    )

    meshes_summary: dict[str, MeshValidationSummary] = {}
    residuals_payload: dict[str, dict[str, Any]] = {}

    for key_name, dir_name in mesh_specs:
        case_dir = of_root / dir_name
        mesh_meta = parse_block_mesh_dict(case_dir / "system" / "blockMeshDict")
        res_df = parse_solver_residuals(case_dir / "log.buoyantSimpleFoam")
        latest_time = int(res_df["iteration"].iloc[-1])

        res_model = ResidualHistoryModel(
            nx=mesh_meta.nx,
            ny=mesh_meta.ny,
            n_cells=mesh_meta.n_cells,
            iterations=res_df["iteration"].tolist(),
            Ux=res_df["Ux"].tolist(),
            Uy=res_df["Uy"].tolist(),
            p_rgh=res_df["p_rgh"].tolist(),
            h=res_df["h"].tolist(),
        )
        residuals_payload[key_name] = res_model.model_dump()

        final_residuals = {f: float(res_df[f].iloc[-1]) for f in SOLVER_FIELDS}
        pp_metrics = parse_postprocessing_metrics(
            case_dir=case_dir,
            mesh_meta=mesh_meta,
            n_channels=n_channels,
            w_physical_m=w_physical_m,
            cp_j_kgk=cp_j_kgk,
        )

        meshes_summary[key_name] = MeshValidationSummary(
            nx=mesh_meta.nx,
            ny=mesh_meta.ny,
            n_cells=mesh_meta.n_cells,
            latest_time=latest_time,
            final_residuals=final_residuals,
            **pp_metrics,
        )

        logger.info(
            "Mesh %s (%dx%d): converged=%d iters, T_out=%.4f K, T_wall_min=%.4f C, DeltaP=%.4f Pa",
            key_name,
            mesh_meta.nx,
            mesh_meta.ny,
            latest_time,
            pp_metrics["T_out_bulk_K"],
            pp_metrics["T_wall_min_C"],
            pp_metrics["DeltaP_Pa"],
        )

    coarse = meshes_summary["coarse_140x30"]
    fine = meshes_summary["fine_280x60"]

    eps_q_pct = abs(fine.Q_ent_total_W - q_0d_w) / abs(q_0d_w) * 100.0
    eps_wall_pct = abs(fine.Q_wall_total_W - q_0d_w) / abs(q_0d_w) * 100.0
    delta_t_out_k = fine.T_out_bulk_K - t_out_0d_k
    frost_risk = fine.T_wall_min_C < 0.0
    second_law_consistent = t_evap_4_c < fine.T_wall_min_C < fine.T_out_bulk_C

    cross_val = CrossValidationSummary(
        Q_0D_W=q_0d_w,
        Q_wall_CFD_W=fine.Q_wall_total_W,
        Q_ent_CFD_W=fine.Q_ent_total_W,
        eps_Q_pct=eps_q_pct,
        eps_wall_pct=eps_wall_pct,
        T_out_0D_K=t_out_0d_k,
        T_out_CFD_K=fine.T_out_bulk_K,
        DeltaT_out_K=delta_t_out_k,
        T_wall_min_C=fine.T_wall_min_C,
        frost_risk=frost_risk,
        second_law_consistent=second_law_consistent,
    )

    mesh_indep = MeshIndependenceSummary(
        rel_diff_T_out_pct=abs(fine.T_out_bulk_C - coarse.T_out_bulk_C)
        / abs(fine.T_out_bulk_C)
        * 100.0,
        rel_diff_Q_ent_pct=abs(fine.Q_ent_total_W - coarse.Q_ent_total_W)
        / abs(fine.Q_ent_total_W)
        * 100.0,
        rel_diff_T_wall_min_pct=abs(fine.T_wall_min_C - coarse.T_wall_min_C)
        / abs(fine.T_wall_min_C)
        * 100.0,
        rel_diff_DeltaP_pct=abs(fine.DeltaP_Pa - coarse.DeltaP_Pa) / abs(fine.DeltaP_Pa) * 100.0,
    )

    fine_dir = of_root / "mesh_fine_280x60"
    fine_meta = parse_block_mesh_dict(fine_dir / "system" / "blockMeshDict")
    axial_df = extract_axial_profiles(fine_dir, fine.latest_time, fine_meta)
    outlet_df = extract_outlet_profile(fine_dir, fine.latest_time)

    profiles = ProfilesSummary(
        axial_x_m=axial_df["axial_x_m"].tolist(),
        T_wall_C=axial_df["T_wall_C"].tolist(),
        T_bulk_C=axial_df["T_bulk_C"].tolist(),
        outlet_y_mm=outlet_df["outlet_y_mm"].tolist(),
        T_outlet_y_C=outlet_df["T_outlet_y_C"].tolist(),
        U_outlet_y_m_s=outlet_df["U_outlet_y_m_s"].tolist(),
    )

    payload_model = CFDValidationPayload(
        meshes=meshes_summary,
        cross_validation=cross_val,
        mesh_independence=mesh_indep,
        profiles=profiles,
    )
    cfd_dict = payload_model.model_dump()

    cfd_file.parent.mkdir(parents=True, exist_ok=True)
    cfd_file.write_text(json.dumps(cfd_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    res_file.write_text(
        json.dumps(residuals_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(
        "Exported CFD validation (eps_Q=%.4f%%, DeltaT_out=%.5f K) to %s and %s",
        eps_q_pct,
        delta_t_out_k,
        cfd_file,
        res_file,
    )
    return cfd_dict, residuals_payload


def main() -> None:
    """CLI entrypoint extracting OpenFOAM CFD validation and residuals JSONs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    repo_root = Path(__file__).resolve().parent.parent
    extract_and_export_cfd_validation(repo_root=repo_root)


if __name__ == "__main__":
    main()
