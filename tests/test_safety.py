"""Vérifie la projection de sécurité (safety.py), sans EV2Gym."""

import numpy as np
import pytest

from flexpark.envir.safety import project_actions

N = 4


def _project(actions, present=None, v2g=None, tr_upper=100.0, tr_lower=-100.0):
    """Cas simple : 4 bornes de 22 kW, VE de 11 kW, un seul transformateur."""
    return project_actions(
        actions=np.array(actions, dtype=float),
        present=np.ones(N, bool) if present is None else np.array(present),
        v2g_allowed=np.ones(N, bool) if v2g is None else np.array(v2g),
        ev_max_charge_kw=np.full(N, 11.0),
        ev_max_discharge_kw=np.full(N, 11.0),
        port_max_charge_kw=np.full(N, 22.0),
        port_max_discharge_kw=np.full(N, 22.0),
        port_transformer=np.zeros(N, int),
        tr_upper_kw=np.array([tr_upper]),
        tr_lower_kw=np.array([tr_lower]),
    )


def test_empty_port_gets_zero():
    a = _project([1, 1, 1, 1], present=[True, False, True, False])
    assert a[1] == 0 and a[3] == 0


def test_no_v2g_without_contract():
    # contrainte (25) : décharge interdite sur les ports sans contrat flexible
    a = _project([-1, -1, 0.5, -0.5], v2g=[True, False, True, False])
    assert a[0] < 0
    assert a[1] == 0 and a[3] == 0
    assert a[2] > 0                                       # la charge reste permise


def test_ev_power_cap():
    # VE de 11 kW sur borne de 22 kW : a ≤ 0.5
    a = _project([1, 1, -1, -1])
    assert np.allclose(np.abs(a), 0.5)


@pytest.mark.parametrize("limit", [5.0, 20.0, 30.0])
def test_transformer_upper_limit(limit):
    a = _project([1, 1, 1, 1], tr_upper=limit)
    assert np.sum(a[a > 0] * 22.0) <= limit + 1e-9


def test_transformer_lower_limit():
    a = _project([-1, -1, -1, -1], tr_lower=-15.0)
    assert np.sum(-a[a < 0] * 22.0) <= 15.0 + 1e-9


def test_scaling_is_proportional():
    # tout le monde est réduit dans la même proportion
    a = _project([0.5, 0.25, 0, 0], tr_upper=8.25)        # demande 16.5 kW -> moitié
    assert a[0] / a[1] == pytest.approx(2.0)


def test_nan_and_out_of_range_actions():
    a = _project([np.nan, 5.0, -5.0, 0.2])
    assert np.all(np.isfinite(a)) and np.all(np.abs(a) <= 1)


def test_random_actions_always_safe():
    rng = np.random.default_rng(0)
    for _ in range(500):
        v2g = rng.random(N) < 0.5
        a = _project(rng.uniform(-3, 3, N), v2g=v2g, tr_upper=25.0, tr_lower=-10.0)
        assert np.sum(a[a > 0] * 22.0) <= 25.0 + 1e-9
        assert np.sum(-a[a < 0] * 22.0) <= 10.0 + 1e-9
        assert np.all(a[~v2g] >= 0)
