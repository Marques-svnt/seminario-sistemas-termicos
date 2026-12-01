"""Invariants of the tracer advection used by the 3D evaporator animation."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.interpolate import RegularGridInterpolator

from paraview.render_animation_3d import advect_particles

L_MM, H_MM = 350.0, 4.0


def _poiseuille_interp() -> RegularGridInterpolator:
    y = np.linspace(0.0, H_MM, 31)
    x = np.linspace(0.0, L_MM, 51)
    eta = y / H_MM
    ux = np.tile((6.0 * 1.8 * eta * (1.0 - eta))[:, None], (1, x.size))
    return RegularGridInterpolator((y, x), ux, bounds_error=False, fill_value=None)


@settings(max_examples=50, deadline=None)
@given(dt_s=st.floats(1e-5, 0.5), seed=st.integers(0, 10_000))
def test_tracers_stay_inside_channel(dt_s: float, seed: int) -> None:
    """Every tracer remains in [0, L] x [0, H] after a step, whatever dt."""
    rng = np.random.default_rng(seed)
    pos = np.column_stack((rng.uniform(0, L_MM, 200), rng.uniform(0, H_MM, 200)))
    new = advect_particles(pos, _poiseuille_interp(), dt_s, L_MM, H_MM, rng)
    assert new.shape == pos.shape
    assert np.all((new[:, 0] >= 0.0) & (new[:, 0] <= L_MM))
    assert np.all((new[:, 1] >= 0.0) & (new[:, 1] <= H_MM))


def test_centerline_tracer_moves_at_local_velocity() -> None:
    """A tracer on the centreline advances u_max * dt (1.5 * 1.8 m/s for Poiseuille)."""
    rng = np.random.default_rng(0)
    pos = np.array([[10.0, H_MM / 2]])
    new = advect_particles(pos, _poiseuille_interp(), 1e-3, L_MM, H_MM, rng)
    np.testing.assert_allclose(new[0, 0] - 10.0, 1.5 * 1.8 * 1e-3 * 1000.0, rtol=1e-6)
    assert new[0, 1] == H_MM / 2
