"""Guards surface extrapolation, expiry settlement of scenarios, and the Covid window rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hedging"))

from hedging.delta_surface import iv_from_delta_surface  # noqa: E402
from hedging.hedging_backtest_utils import (  # noqa: E402
    MONEYNESS_GRID,
    TAU_GRID,
    _bilinear_interp,
    intrinsic_values,
    scenarios_to_solver_arrays,
)
from summarize_hedging_results import _covid_mask  # noqa: E402


def _affine(m, tau):
    return 0.2 + 0.1 * (m - 1.0) + 0.05 * tau


def test_scenario_surface_is_exact_on_affine_surfaces_inside_and_outside_the_grid():
    m_grid, tau_grid = MONEYNESS_GRID, TAU_GRID
    surface = _affine(m_grid[:, None], tau_grid[None, :])[None, :, :].repeat(3, axis=0)
    m_query = np.array([[0.5, 0.95, 1.6], [0.3, 1.0, 1.45], [0.62, 1.33, 2.0]])
    tau_query = np.array([0.5 / 365, 0.3, 1.4])
    got = _bilinear_interp(surface, m_grid, tau_grid, m_query, tau_query)
    assert np.allclose(got, _affine(m_query, tau_query[None, :]))


def test_scenarios_settle_at_payoff_on_the_expiry_step():
    target = pd.DataFrame({"cp_flag": ["C", "P"], "strike": [100.0, 100.0], "tau": [1 / 365] * 2})
    hedges = pd.DataFrame({"cp_flag": ["C", "P", "C"], "strike": [95.0, 105.0, 100.0], "tau": [1 / 365] * 3})
    spots = np.array([90.0, 100.0, 110.0])
    surfaces = np.full((3, len(MONEYNESS_GRID), len(TAU_GRID)), 0.2)
    target_now = np.array([3.0, 2.0])
    hedges_now = np.array([6.0, 7.0, 3.0])
    d_target, d_hedges = scenarios_to_solver_arrays(
        spots, surfaces, 100.0, target, hedges, target_now, hedges_now, settle=True
    )
    expected_target = np.array([intrinsic_values(target, s).sum() for s in spots]) - target_now.sum()
    expected_hedges = np.stack([intrinsic_values(hedges, s) for s in spots]) - hedges_now
    assert np.allclose(d_target, expected_target)
    assert np.allclose(d_hedges, expected_hedges)


def test_marking_surface_extrapolates_linearly_in_moneyness_and_days():
    spot = 100.0
    rows = []
    for days in (30.0, 60.0):
        for m in (0.9, 0.95, 1.0, 1.05, 1.1):
            rows.append({"cp_flag": "C", "days": days, "impl_strike": m * spot,
                         "impl_volatility": _affine(m, days / 365)})
    day_df = pd.DataFrame(rows)
    for m, days in [(1.02, 45.0), (1.3, 45.0), (0.7, 30.0), (1.0, 90.0), (1.2, 10.0)]:
        got = iv_from_delta_surface(day_df, spot, "C", m * spot, days)
        assert got == pytest.approx(_affine(m, days / 365), abs=1e-12)


def test_covid_exclusion_drops_whole_windows():
    df = pd.DataFrame({
        "window_start": ["2020-02-03", "2020-02-03", "2020-03-02", "2020-07-01", "2020-07-01", "2020-08-03"],
        "rebalance_date": ["2020-02-20", "2020-03-02", "2020-03-10", "2020-07-10", "2020-07-28", "2020-08-10"],
    })
    assert _covid_mask(df).tolist() == [False, False, True, True, True, False]
    with pytest.raises(ValueError):
        _covid_mask(df.drop(columns="window_start"))
    with pytest.raises(ValueError):
        _covid_mask(df.assign(window_start=[None, "2020-02-03", "2020-03-02", "2020-07-01", "2020-07-01", "2020-08-03"]))
