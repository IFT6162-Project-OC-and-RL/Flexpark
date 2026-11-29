"""Vérifie la récompense et les contraintes sur de vraies journées EV2Gym."""

from pathlib import Path

import numpy as np
import pytest
import torch

from flexpark.agents.soft_q import bellman_target
from flexpark.baselines.heuristics import AFAP, PriceAware
from flexpark.baselines.mpc import ContractMPC, departure_weights
from flexpark.envir.flexpark_env import FlexParkEnv

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env():
    e = FlexParkEnv(ROOT / "configs" / "workplace_10.yaml", ROOT / "configs" / "drivers.yaml")
    yield e
    e.close()


def _play(env, policy, seed):
    """Joue une journée ; renvoie la liste des (reward, info) et des VE vus."""
    env.reset(seed=seed)
    steps, seen, done = [], {}, False
    while not done:
        for ev in env.port_evs():
            if ev is not None:
                seen[ev.flex_id] = ev
        _, r, done, _, info = env.step(policy(env))
        steps.append((r, info))
    return steps, seen


def _random(env, rng=np.random.default_rng(0)):
    return rng.uniform(-1, 1, env.action_space.shape)


def test_mpc_conditions_departures_on_car_still_connected():
    weights = departure_weights(center=-2, spread=2, remaining=8)
    assert weights.sum() == pytest.approx(1)
    assert weights[0] > weights[1] > weights[2] > 0
    np.testing.assert_array_equal(departure_weights(20, 0, 3), [0, 0, 1])


def test_fitted_q_soft_backup_and_terminal_reward():
    future = torch.tensor([[2.0, 2.0], [300.0, 300.0]])
    terminal = torch.tensor([False, True])
    reward = torch.tensor([1.0, -3.0])
    torch.testing.assert_close(bellman_target(reward, future, terminal, 0.0), torch.tensor([3.0, -3.0]))
    torch.testing.assert_close(
        bellman_target(reward, future, terminal, 0.5),
        torch.tensor([3.0 + 0.5 * np.log(2.0), -3.0], dtype=torch.float32),
    )


def test_contract_mpc_respects_v2g_permission_and_transformer_limit(env):
    steps, seen = _play(env, ContractMPC().act, seed=0)
    assert seen
    assert max(info["overload_kw"] for _, info in steps) < 1e-3
    for _, info in steps:
        for event in info["events"]:
            if event["type"] == "departure" and event["contract"] == env.default.name:
                assert event["v2g_kwh"] == 0


@pytest.mark.parametrize("seed", [0, 1])
def test_transformer_never_overloaded(env, seed):
    steps, _ = _play(env, _random, seed)
    assert max(info["overload_kw"] for _, info in steps) == 0


@pytest.mark.parametrize("seed", [0, 1])
def test_no_discharge_without_contract(env, seed):
    steps, _ = _play(env, _random, seed)
    for _, info in steps:
        for e in info["events"]:
            if e["type"] == "departure" and e["contract"] == "c0":
                assert e["v2g_kwh"] == 0


def test_reward_is_sum_of_terms(env):
    steps, _ = _play(env, _random, 0)
    for r, info in steps:
        t = info["terms"]
        assert r == pytest.approx(t["payment"] + t["grid"] - t["wear"])


def test_per_ev_accounting_matches_totals(env):
    # La somme des bilans par VE (au départ) = la somme des termes par pas
    steps, _ = _play(env, _random, 0)
    deps = [e for _, info in steps for e in info["events"] if e["type"] == "departure"]
    for key in ("payment", "grid", "wear"):
        assert sum(d[key] for d in deps) == pytest.approx(sum(info["terms"][key] for _, info in steps))


def test_no_offer_means_full_price(env):
    steps, seen = _play(env, AFAP("none").act, 0)
    assert all(ev.flex_contract.name == "c0" for ev in seen.values())
    deps = [e for _, info in steps for e in info["events"] if e["type"] == "departure"]
    assert sum(d["discount"] for d in deps) == 0


def test_afap_signs(env):
    # AFAP sans contrat : on encaisse (a ≥ 0), on achète au réseau ((c)−(b) ≤ 0), on use (d ≥ 0)
    steps, _ = _play(env, AFAP("none").act, 0)
    assert all(info["terms"]["payment"] >= 0 for _, info in steps)
    assert all(info["terms"]["grid"] <= 1e-9 for _, info in steps)
    assert all(info["terms"]["wear"] >= 0 for _, info in steps)
    assert all(info["cost"] >= 0 for _, info in steps)


def test_same_seed_same_drivers_across_policies(env):
    # Comparaison équitable : mêmes VE et même départ déclaré quelle que soit la politique
    _, seen_a = _play(env, AFAP("none").act, 3)
    _, seen_b = _play(env, PriceAware("all").act, 3)
    key = lambda evs: sorted((ev.time_of_arrival, ev.flex_declared_departure, round(ev.flex_xi, 9))
                             for ev in evs.values())
    assert key(seen_a) == key(seen_b)
