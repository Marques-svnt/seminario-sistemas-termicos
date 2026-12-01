"""Unit and property-based tests for the 0D R-134a cycle and 2D evaporator coupling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandera.errors as pa_errors
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from analysis.cycle_0d import (
    CycleInputConfig,
    EvaporatorCouplingConfig,
    ThermodynamicStatesSchema,
    compute_cycle_performance,
    compute_evaporator_coupling,
    compute_parametric_cop_sweep,
    linear_interpolate,
    lookup_sat_by_pressure,
    lookup_sat_by_temp,
    lookup_superheated_by_ps,
    lookup_superheated_by_pt,
    run_ex_11_2_analysis,
    solve_cycle_states,
)


def test_ex_11_2_states_match_cengel_tables() -> None:
    """Verify exact state properties 1, 2s, 2, 3, and 4 against Çengel Ex. 11-2."""
    cfg = CycleInputConfig()
    df = solve_cycle_states(cfg)
    states = df.set_index("state_id")

    # State 1: 0.14 MPa, -10 °C
    assert states.loc["1", "T_sat_C"] == pytest.approx(-18.77, abs=1e-6)
    assert states.loc["1", "DeltaT_sup_C"] == pytest.approx(8.77, abs=1e-6)
    assert states.loc["1", "h_kJ_kg"] == pytest.approx(246.36, abs=1e-6)
    assert states.loc["1", "s_kJ_kgK"] == pytest.approx(0.9724, abs=1e-6)

    # State 2: 0.80 MPa, 50 °C
    assert states.loc["2", "T_sat_C"] == pytest.approx(31.31, abs=1e-6)
    assert states.loc["2", "h_kJ_kg"] == pytest.approx(286.69, abs=1e-6)
    assert states.loc["2", "s_kJ_kgK"] == pytest.approx(0.9802, abs=1e-6)

    # State 2s: 0.80 MPa, s2s = s1 = 0.9724 kJ/(kg*K)
    expected_h2s = 276.45 + ((0.9724 - 0.9480) / (0.9802 - 0.9480)) * (286.69 - 276.45)
    assert states.loc["2s", "s_kJ_kgK"] == pytest.approx(0.9724, abs=1e-6)
    assert states.loc["2s", "h_kJ_kg"] == pytest.approx(expected_h2s, rel=1e-12)
    assert states.loc["2s", "h_kJ_kg"] == pytest.approx(284.21, abs=1e-3)

    # State 3: 0.72 MPa, 26 °C (subcooled)
    assert states.loc["3", "T_sat_C"] == pytest.approx(27.638, abs=1e-6)
    assert states.loc["3", "DeltaT_sub_C"] == pytest.approx(1.638, abs=1e-6)
    assert states.loc["3", "h_kJ_kg"] == pytest.approx(87.83, abs=1e-6)

    # State 4: 0.15 MPa, isenthalpic throttling h4 = h3
    assert states.loc["4", "h_kJ_kg"] == pytest.approx(87.83, abs=1e-6)
    assert states.loc["4", "T_C"] == pytest.approx(-17.185, abs=1e-6)
    assert states.loc["4", "quality"] == pytest.approx(0.2781411441, abs=1e-5)


def test_ex_11_2_performance_and_conservation() -> None:
    """Verify full-precision Ex. 11-2 performance, First Law, and COP_BC = COP_R + 1."""
    cfg = CycleInputConfig()
    states_df = solve_cycle_states(cfg)
    perf = compute_cycle_performance(states_df, cfg.mass_flow_kg_s)

    assert perf.Q_dot_L_kW == pytest.approx(7.9265, abs=1e-12)
    assert perf.W_dot_comp_kW == pytest.approx(2.0165, abs=1e-12)
    assert perf.Q_dot_H_kW == pytest.approx(9.9430, abs=1e-12)
    assert perf.eta_C == pytest.approx(0.9385, abs=1e-4)
    assert perf.COP_R == pytest.approx(3.930820728985869, rel=1e-12)
    assert perf.COP_BC == pytest.approx(4.930820728985869, rel=1e-12)
    assert abs(perf.Q_dot_L_kW + perf.W_dot_comp_kW - perf.Q_dot_H_kW) < 1e-12
    assert abs(perf.COP_BC - (perf.COP_R + 1.0)) < 1e-12


def test_table_interpolations_and_bounds() -> None:
    """Verify linear/bilinear interpolation accuracy and out-of-range ValueError handling."""
    assert linear_interpolate(1.5, [1.0, 2.0], [10.0, 20.0]) == pytest.approx(15.0)
    assert linear_interpolate(1.0, [1.0, 2.0], [10.0, 20.0]) == pytest.approx(10.0)
    with pytest.raises(ValueError, match="outside table bounds"):
        linear_interpolate(0.5, [1.0, 2.0], [10.0, 20.0])

    sat_26 = lookup_sat_by_temp(26.0)
    assert sat_26["h_f"] == pytest.approx(87.83, abs=1e-6)
    sat_150 = lookup_sat_by_pressure(150.0)
    assert sat_150["T_sat_C"] == pytest.approx(-17.185, abs=1e-6)

    # Bilinear pressure interpolation between 0.14 and 0.18 MPa at 0 °C
    pt_mid = lookup_superheated_by_pt(0.16, 0.0)
    assert 253.58 < pt_mid["h_kJ_kg"] < 254.60

    ps_exact = lookup_superheated_by_ps(0.80, 0.9724)
    assert 40.0 < ps_exact["T_C"] < 50.0

    with pytest.raises(ValueError, match="below saturation"):
        lookup_superheated_by_pt(0.80, 20.0)


def test_pydantic_rejects_invalid_inputs() -> None:
    """Verify Pydantic v2 rejects negative mass flow, invalid pressures, and T_in <= 0."""
    with pytest.raises(ValidationError):
        CycleInputConfig(mass_flow_kg_s=-0.05)
    with pytest.raises(ValidationError):
        CycleInputConfig(mass_flow_kg_s=0.0)
    with pytest.raises(ValidationError):
        CycleInputConfig(P1_MPa=0.90, P2_MPa=0.80)
    with pytest.raises(ValidationError):
        CycleInputConfig(P3_MPa=0.14, P4_MPa=0.15)
    with pytest.raises(ValidationError):
        CycleInputConfig(T1_C=55.0, T2_C=50.0)

    with pytest.raises(ValidationError):
        EvaporatorCouplingConfig(T_in_K=0.0)
    with pytest.raises(ValidationError):
        EvaporatorCouplingConfig(T_in_K=-10.0)
    with pytest.raises(ValidationError):
        EvaporatorCouplingConfig(N_channels=0)
    with pytest.raises(ValidationError):
        EvaporatorCouplingConfig(H_m=-0.004)


def test_pandera_rejects_corrupted_state_table() -> None:
    """Verify Pandera schema rejects invalid state IDs, out-of-range quality, and strict cols."""
    valid_df = solve_cycle_states(CycleInputConfig())

    bad_id = valid_df.copy()
    bad_id.loc[0, "state_id"] = "99"
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        ThermodynamicStatesSchema.validate(bad_id)

    bad_quality = valid_df.copy()
    bad_quality.loc[4, "quality"] = 1.25
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        ThermodynamicStatesSchema.validate(bad_quality)

    extra_col = valid_df.copy()
    extra_col["unexpected"] = 1.0
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        ThermodynamicStatesSchema.validate(extra_col)


def test_evaporator_2d_coupling_nominal_and_turbulent_rejection() -> None:
    """Verify 0D-to-2D coupling values, frost risk + 2nd Law consistency, and Re_Dh < 1500."""
    coupling = compute_evaporator_coupling(7.9265)

    assert coupling.Re_Dh == pytest.approx(957.878453, rel=1e-5)
    assert coupling.Re_Dh < 1500.0
    assert coupling.m_dot_channel_kg_s == pytest.approx(0.0043344, rel=1e-9)
    assert coupling.m_dot_total_kg_s == pytest.approx(0.65016, rel=1e-9)
    assert coupling.DeltaT_air_0D_K == pytest.approx(12.118900966, rel=1e-6)
    assert coupling.T_out_0D_K == pytest.approx(286.031099034, rel=1e-6)
    assert coupling.T_out_0D_C == pytest.approx(12.881099034, rel=1e-5)
    assert coupling.q_wall_W_m2 == pytest.approx(-301.9619047619048, rel=1e-9)
    assert coupling.L_h_m < coupling.L_m
    assert coupling.L_t_m < coupling.L_m

    # Frost risk (< 0 °C) while respecting 2nd Law (> refrigerant T4 = -17.185 °C)
    assert -17.185 < coupling.T_wall_min_analytical_C < 0.0

    with pytest.raises(ValueError, match="Laminar regime requirement violated"):
        compute_evaporator_coupling(7.9265, EvaporatorCouplingConfig(U_in_m_s=4.0))


def test_parametric_cop_sweep_physics() -> None:
    """Verify Carnot >= Ideal VC > Real VC and cold-climate COP/density degradation."""
    sweep = compute_parametric_cop_sweep()
    assert len(sweep) == 9

    for row in sweep:
        assert row["COP_BC_carnot"] > row["COP_BC_ideal_vc"] > row["COP_BC_real_vc"] > 1.0
        assert math.isclose(row["COP_BC_real_vc"], row["COP_R_real_vc"] + 1.0, rel_tol=1e-12)

    # As evaporator temperature rises from -25 °C to 10 °C, COP_BC and suction density increase
    assert sweep[-1]["COP_BC_real_vc"] > sweep[0]["COP_BC_real_vc"]
    assert sweep[-1]["rho_suction_kg_m3"] > sweep[0]["rho_suction_kg_m3"]
    assert sweep[-1]["q_vol_kJ_m3"] > sweep[0]["q_vol_kJ_m3"]


def test_json_export_contract(tmp_path: Path) -> None:
    """Verify cycle_0d.json export structure, values, and zero forbidden references."""
    out_file = tmp_path / "cycle_0d.json"
    run_ex_11_2_analysis(output_path=out_file)

    assert out_file.exists()
    raw_text = out_file.read_text(encoding="utf-8")
    assert "Caderno" not in raw_text

    data = json.loads(raw_text)
    assert data["metadata"]["refrigerant"] == "R-134a"
    assert data["metadata"]["mass_flow_kg_s"] == 0.05
    assert set(data["states"].keys()) == {"1", "2s", "2", "3", "4"}
    assert data["performance"]["Q_dot_L_kW"] == pytest.approx(7.9265, abs=1e-12)
    assert data["performance"]["W_dot_comp_kW"] == pytest.approx(2.0165, abs=1e-12)
    assert data["performance"]["Q_dot_H_kW"] == pytest.approx(9.9430, abs=1e-12)
    assert data["coupling_2d"]["q_wall_W_m2"] == pytest.approx(-301.96190476, rel=1e-7)
    assert len(data["saturation_dome"]) > 20
    assert len(data["parametric_sweep_T_L"]) == 9


# ---------------------------------------------------------------------------
# Property-Based Tests (Hypothesis)
# ---------------------------------------------------------------------------


@given(mass_flow=st.floats(min_value=1e-3, max_value=10.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=50)
def test_property_first_law_and_mass_flow_scaling(mass_flow: float) -> None:
    """First Law, COP_BC = COP_R + 1, and linear scaling with mass flow hold universally."""
    cfg = CycleInputConfig(mass_flow_kg_s=mass_flow)
    states_df = solve_cycle_states(cfg)
    perf = compute_cycle_performance(states_df, mass_flow)

    assert perf.Q_dot_L_kW > 0.0
    assert perf.W_dot_comp_kW > 0.0
    assert perf.Q_dot_H_kW > perf.Q_dot_L_kW
    assert abs(perf.first_law_residual_kW) < 1e-10
    assert abs(perf.cop_identity_residual) < 1e-11

    # Specific energy effects are independent of mass flow
    assert perf.Q_dot_L_kW / mass_flow == pytest.approx(246.36 - 87.83, rel=1e-12)
    assert perf.W_dot_comp_kW / mass_flow == pytest.approx(286.69 - 246.36, rel=1e-12)


@given(
    q_dot_l_kw=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
    n_channels=st.integers(min_value=50, max_value=400),
    h_m=st.floats(min_value=0.002, max_value=0.006, allow_nan=False, allow_infinity=False),
    u_in=st.floats(min_value=0.3, max_value=1.8, allow_nan=False, allow_infinity=False),
    l_m=st.floats(min_value=0.15, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50)
def test_property_evaporator_coupling_conservation_and_laminar(
    q_dot_l_kw: float,
    n_channels: int,
    h_m: float,
    u_in: float,
    l_m: float,
) -> None:
    """2D coupling strictly conserves energy and rejects unphysical/turbulent states."""
    cfg = EvaporatorCouplingConfig(N_channels=n_channels, H_m=h_m, U_in_m_s=u_in, L_m=l_m)
    re_dh = cfg.rho_kg_m3 * u_in * (2.0 * h_m) / cfg.mu_Pa_s
    if re_dh >= 1500.0:
        with pytest.raises(ValueError, match="Laminar regime"):
            compute_evaporator_coupling(q_dot_l_kw, cfg)
        return

    m_dot_total = n_channels * cfg.rho_kg_m3 * u_in * h_m * cfg.W_m
    t_out_k = cfg.T_in_K - (q_dot_l_kw * 1000.0) / (m_dot_total * cfg.cp_J_kgK)
    k_w_mk = cfg.mu_Pa_s * cfg.cp_J_kgK / cfg.Pr
    h_fd = cfg.Nu_fd * k_w_mk / (2.0 * h_m)
    q_wall_mag = (q_dot_l_kw * 1000.0) / (n_channels * cfg.W_m * l_m)
    t_wall_min_k = t_out_k - q_wall_mag / h_fd

    if t_out_k <= 0.0 or t_wall_min_k <= 0.0:
        with pytest.raises(ValueError, match="Non-physical"):
            compute_evaporator_coupling(q_dot_l_kw, cfg)
        return

    out = compute_evaporator_coupling(q_dot_l_kw, cfg)
    assert out.Re_Dh == pytest.approx(2.0 * out.Re_H, rel=1e-12)
    assert -out.q_wall_W_m2 * out.A_total_m2 == pytest.approx(q_dot_l_kw * 1000.0, rel=1e-11)
    assert out.m_dot_total_kg_s * cfg.cp_J_kgK * out.DeltaT_air_0D_K == pytest.approx(
        q_dot_l_kw * 1000.0, rel=1e-11
    )
    assert out.T_wall_min_analytical_K < out.T_out_0D_K < cfg.T_in_K


@given(
    t_l_c=st.floats(min_value=-25.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    eta_c=st.floats(min_value=0.55, max_value=0.99, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40)
def test_property_parametric_sweep_thermodynamic_bounds(t_l_c: float, eta_c: float) -> None:
    """Carnot > Ideal VC > Real VC and COP_BC = COP_R + 1 across valid T_L and eta_C."""
    row = compute_parametric_cop_sweep(T_L_values_C=[t_l_c], eta_C=eta_c)[0]
    assert row["COP_BC_carnot"] > row["COP_BC_ideal_vc"] > row["COP_BC_real_vc"] > 1.0
    assert row["COP_BC_real_vc"] == pytest.approx(row["COP_R_real_vc"] + 1.0, rel=1e-12)
    assert row["rho_suction_kg_m3"] > 0.0
    assert row["q_vol_kJ_m3"] > 0.0
