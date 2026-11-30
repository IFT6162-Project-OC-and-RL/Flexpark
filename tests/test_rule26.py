"""Règle (26) : offrir le contrat flexible seulement si δ π E_req < V_ij(c)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from flexpark.baselines import offer_rule
from flexpark.baselines.heuristics import AFAP
from flexpark.baselines.mpc import MPC
from flexpark.envir.flexpark_env import FlexParkEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import run_episode  # noqa: E402

CONFIG, DRIVERS = ROOT / "configs" / "public_10.yaml", ROOT / "configs" / "drivers.yaml"


@pytest.fixture(scope="module")
def env():
    e = FlexParkEnv(CONFIG, DRIVERS)
    yield e
    e.close()


def _first_pending(env):
    """Avance jusqu'au premier VE dont le contrat n'est pas encore décidé."""
    env.reset(seed=0)
    for _ in range(env.simulation_length):
        for i, ev in enumerate(env.port_evs()):
            if ev is not None and ev.flex_contract is None:
                return i, ev
        env.step(AFAP("none").act(env))
    pytest.fail("no pending EV found")


def test_discount_cost_is_delta_pi_ereq(env):
    _, ev = _first_pending(env)
    expected = env.flexible.discount * env.base_price * ev.flex_e_req
    assert offer_rule.discount_cost(env, ev) == pytest.approx(expected)


def test_value_is_finite_and_offers_only_pending_ports(env):
    port, _ = _first_pending(env)
    assert np.isfinite(offer_rule.flexibility_value(env, port))
    log = []
    offers = offer_rule.rule26_offers(env, log=log)
    pending = {i for i, ev in enumerate(env.port_evs()) if ev is not None and ev.flex_contract is None}
    assert set(np.flatnonzero(offers > 0)) <= pending          # jamais d'offre hors VE en attente
    assert {x["ev"] for x in log} == {env.port_evs()[i].flex_id for i in pending}


@pytest.mark.parametrize("value,offer", [(10.0, True), (0.0, False), (float("nan"), False)])
def test_offer_iff_value_exceeds_discount(env, monkeypatch, value, offer):
    port, ev = _first_pending(env)
    monkeypatch.setattr(offer_rule, "flexibility_value", lambda *a, **k: value)
    offers = offer_rule.rule26_offers(env)
    assert (offers[port] > 0) == offer and offer_rule.discount_cost(env, ev) < 10.0


def test_no_offer_when_flexibility_is_worthless(env):
    # Scénario nominal : V2G non rentable (vente = achat, usure dans les deux sens) → V ≈ 0 < rabais.
    pol = MPC("rule26")
    r = run_episode(env, pol, seed=0)
    assert r["offered"] == 0 and pol.offer_log
    assert all(x["value"] < x["cost"] for x in pol.offer_log)


def test_offers_when_v2g_is_well_paid(tmp_path):
    # Revente V2G 3× plus chère : la flexibilité vaut plus que le rabais pour la plupart des VE.
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["discharge_price_factor"] = 3
    path = tmp_path / "v2g3.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = FlexParkEnv(path, DRIVERS)
    try:
        none = run_episode(env, MPC("none"), seed=0)
        pol = MPC("rule26")
        rule = run_episode(env, pol, seed=0)
    finally:
        env.close()
    assert rule["offered"] > 0
    assert all(x["offer"] == (x["value"] > x["cost"]) for x in pol.offer_log)
    assert rule["J"] > none["J"]
