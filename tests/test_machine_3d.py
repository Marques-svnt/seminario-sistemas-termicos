"""Invariants of the refrigerant loop path/temperature used by the cover machine animation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paraview.render_machine_3d import build_loop, loop_temperature_profile

STATES = json.loads(
    (Path(__file__).resolve().parents[1] / "presentation/public/data/cycle_0d.json").read_text(
        encoding="utf-8"
    )
)["states"]


def test_loop_arclength_strictly_increasing() -> None:
    """Consecutive path vertices are distinct, so arclength interpolation is well posed."""
    pts, ranges = build_loop()
    s, temps = loop_temperature_profile(pts, ranges, STATES)
    assert np.all(np.diff(s) > 0.0)
    assert temps.shape == (len(pts),)


def test_temperatures_follow_example_11_2_states() -> None:
    """Discharge at T2, valve outlet at T4, compressor inlet at T1, all within [T4, T2]."""
    pts, ranges = build_loop()
    _, temps = loop_temperature_profile(pts, ranges, STATES)
    t1, t2, t3, t4 = (STATES[k]["T_C"] for k in ("1", "2", "3", "4"))
    assert temps[0] == t2
    assert temps[ranges["valve"][0]] == t3
    assert temps[ranges["valve"][1]] == t4
    assert np.isclose(temps[ranges["suction"][1]], t1)
    assert temps.min() >= t4 and temps.max() <= t2
