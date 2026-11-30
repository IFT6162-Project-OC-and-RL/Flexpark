"""Tests du MPC, de l'oracle, du programme linéaire et de l'observation avec horizon."""

import sys
from pathlib import Path

import numpy as np
import pytest

from flexpark.baselines.heuristics import AFAP, PriceAware
from flexpark.baselines.lp_model import EVPlanInput, solve_charging_lp
from flexpark.baselines.mpc import MPC
from flexpark.baselines.oracle_milp import Oracle
from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.envir.flexpark_env_horizon import FlexParkEnvHorizon
from flexpark.envir.observation_horizon import observation_size

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import run_episode  # noqa: E402

CONFIG, DRIVERS = ROOT / "configs" / "public_10.yaml", ROOT / "configs" / "drivers.yaml"


# Programme linéaire, sur un cas jouet calculable à la main.

def _one_ev(**kw):
    base = dict(key="A", start=0, end=7, e0=10.0, e_min=5.0, cap=50.0, p_ch=10.0, p_dis=0.0,
                e_target=15.0, target=7, price_driver=0.40)
    base.update(kw)
    return EVPlanInput(**base)


def test_lp_charges_at_cheapest_steps():
    # Prix bas aux pas 2 et 5, avec une capacité de 15 kWh pour imposer un arbitrage.
    # Le tarif conducteur dépasse les prix d’achat ; l’usure est nulle.
    p = np.array([0.30, 0.30, 0.05, 0.30, 0.30, 0.10, 0.30, 0.30])
    plans, value = solve_charging_lp([_one_ev(cap=15.0)], p, p, np.full((1, 8), 100.0), np.full((1, 8), -100.0),
                                     dt=1.0, wear=0.0, penalty=1.0)
    plan = plans["A"]
    assert plan[2] == pytest.approx(5.0)                       # tout au prix le plus bas
    assert np.sum(plan) == pytest.approx(5.0)
    assert value == pytest.approx(5.0 * (0.40 - 0.05))


def test_lp_respects_transformer_limit():
    p = np.full(8, 0.10)
    evs = [_one_ev(key="A"), _one_ev(key="B")]
    plans, _ = solve_charging_lp(evs, p, p, np.full((1, 8), 6.0), np.full((1, 8), -6.0), 1.0, 0.0, 1.0)
    total = plans["A"] + plans["B"]
    assert np.all(total <= 6.0 + 1e-6)


def test_lp_no_v2g_without_permission():
    p = np.array([0.05, 0.50, 0.05, 0.50, 0.05, 0.50, 0.05, 0.50])
    plans, _ = solve_charging_lp([_one_ev(p_dis=0.0)], p, p, np.full((1, 8), 100.0), np.full((1, 8), -100.0),
                                 1.0, 0.0, 1.0)
    assert np.all(plans["A"] >= -1e-9)


def test_lp_v2g_arbitrage_when_allowed():
    # décharger cher (0.50) puis recharger bon marché (0.05) rapporte 0.45 − 2κ par kWh
    p = np.array([0.50, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    plans, _ = solve_charging_lp([_one_ev(p_dis=10.0, e0=40.0, e_target=40.0, cap=40.0)], p, p,
                                 np.full((1, 8), 100.0), np.full((1, 8), -100.0), 1.0, 0.02, 1.0)
    assert plans["A"][0] < -1.0                                 # il décharge au pas cher


def test_lp_slack_when_target_unreachable():
    # 8 pas × 10 kW = 80 kWh max, mais il en faut 100 : pas d'erreur, l'écart est pénalisé
    plans, _ = solve_charging_lp([_one_ev(cap=200.0, e_target=110.0)], np.full(8, 0.1), np.full(8, 0.1),
                                 np.full((1, 8), 100.0), np.full((1, 8), -100.0), 1.0, 0.0, 1.0)
    assert np.sum(plans["A"]) == pytest.approx(80.0)


# Observation avec horizon.

def test_horizon_observation_size():
    env = FlexParkEnvHorizon(CONFIG, DRIVERS)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (observation_size(10),) == env.observation_space.shape
        for _ in range(40):
            obs, *_ = env.step(AFAP("none").act(env))
        assert np.all(np.isfinite(obs))
    finally:
        env.close()


# Mpc et oracle sur une vraie journée.

@pytest.fixture(scope="module")
def env():
    e = FlexParkEnv(CONFIG, DRIVERS)
    yield e
    e.close()


def test_mpc_actions_valid_and_safe(env):
    env.reset(seed=0)
    mpc = MPC("none")
    for _ in range(50):
        a = mpc.act(env)
        assert a.shape == (2 * env.n_ports,) and np.all(np.abs(a) <= 1.0 + 1e-9)
        _, _, done, _, info = env.step(a)
        assert info["overload_kw"] == 0
        if done:
            break


def test_ordering_on_day_zero(env):
    # Sur la journée 0 : oracle ≥ MPC ≥ AFAP (avec une petite tolérance numérique)
    J = {name: run_episode(env, pol, 0)["J"] for name, pol in
         [("AFAP", AFAP("none")), ("MPC", MPC("none")), ("Oracle", Oracle("none"))]}
    assert J["MPC"] >= J["AFAP"]
    assert J["Oracle"] >= J["MPC"] - 0.05


def test_oracle_refuses_offer_all():
    with pytest.raises(ValueError):
        Oracle("all")
