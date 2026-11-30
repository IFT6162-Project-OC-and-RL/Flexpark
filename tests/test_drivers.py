"""Tests de l’acceptation des contrats et des départs déclarés."""

import pytest

from flexpark.envir.drivers import sigmoid


def test_sigmoid_center():
    # utilité nulle : le conducteur est indifférent, 50 % d'acceptation
    assert sigmoid(0) == pytest.approx(0.5)


def test_sigmoid_symmetry():
    # σ(−u) = 1 − σ(u)
    for u in (0.5, 2.0, 7.0):
        assert sigmoid(-u) == pytest.approx(1 - sigmoid(u))


def test_sigmoid_increasing():
    assert sigmoid(-1) < sigmoid(0) < sigmoid(1)


def test_sigmoid_extreme_values_do_not_crash():
    # math.exp(1000) déborde (OverflowError) : il faut une version stable
    assert sigmoid(1000) == pytest.approx(1.0)
    assert sigmoid(-1000) == pytest.approx(0.0)


from pathlib import Path

from flexpark.envir.drivers import DriverParams, load_driver_params

ROOT = Path(__file__).resolve().parents[1]


def test_load_driver_params():
    params = load_driver_params(ROOT / "configs" / "drivers.yaml")
    assert params == DriverParams(beta0=-0.5, beta_discount=1.0, beta_risk=0.2)


from flexpark.envir.contracts import flexible_contract
from flexpark.envir.drivers import acceptance_utility

PARAMS = DriverParams(beta0=-0.5, beta_discount=1.0, beta_risk=0.2)


def test_utility_reference_case():
    # u = -0.5 + 1.0 * (0.15 * 0.40 * 20) - 0.2 * (0.2 * 20) = -0.1
    c = flexible_contract(discount=0.15, guarantee=0.8)
    assert acceptance_utility(c, 0.40, 20, PARAMS) == pytest.approx(-0.1)


def test_bigger_discount_increases_utility():
    low = acceptance_utility(flexible_contract(0.10, 0.8), 0.40, 20, PARAMS)
    high = acceptance_utility(flexible_contract(0.30, 0.8), 0.40, 20, PARAMS)
    assert high > low


def test_weaker_guarantee_decreases_utility():
    safe = acceptance_utility(flexible_contract(0.15, 0.9), 0.40, 20, PARAMS)
    risky = acceptance_utility(flexible_contract(0.15, 0.5), 0.40, 20, PARAMS)
    assert risky < safe


def test_no_demand_gives_base_utility():
    # E^req = 0 : ni gain ni risque, il reste β0
    assert acceptance_utility(flexible_contract(), 0.40, 0, PARAMS) == pytest.approx(-0.5)


from flexpark.envir.drivers import acceptance_probability


def test_probability_reference_case():
    # p = σ(-0.1) ≈ 0.475
    p = acceptance_probability(flexible_contract(0.15, 0.8), 0.40, 20, PARAMS)
    assert p == pytest.approx(0.4750, abs=1e-4)


def test_probability_is_a_probability():
    for delta, rho, e_req in [(0.0, 0.0, 80), (0.5, 1.0, 80), (0.15, 0.8, 0)]:
        p = acceptance_probability(flexible_contract(delta, rho), 0.40, e_req, PARAMS)
        assert 0.0 <= p <= 1.0


import numpy as np

from flexpark.envir.drivers import sample_acceptance


def test_sample_returns_bool():
    assert isinstance(sample_acceptance(0.5, np.random.default_rng(0)), bool)


def test_sample_certain_cases():
    rng = np.random.default_rng(0)
    assert all(sample_acceptance(1.0, rng) for _ in range(100))      # accepte toujours
    assert not any(sample_acceptance(0.0, rng) for _ in range(100))  # refuse toujours


def test_sample_frequency_matches_probability():
    # Loi des grands nombres : sur 10 000 tirages, la fréquence ≈ p
    rng = np.random.default_rng(42)
    freq = np.mean([sample_acceptance(0.3, rng) for _ in range(10_000)])
    assert freq == pytest.approx(0.3, abs=0.02)


def test_sample_reproducible_with_same_seed():
    # Même graine -> même suite de réponses (indispensable pour comparer les méthodes)
    rng1, rng2 = np.random.default_rng(7), np.random.default_rng(7)
    seq1 = [sample_acceptance(0.5, rng1) for _ in range(50)]
    seq2 = [sample_acceptance(0.5, rng2) for _ in range(50)]
    assert seq1 == seq2


# Départs déclarés.

from flexpark.envir.drivers import DepartureParams, declare_departure, load_departure_params


def test_load_departure_params():
    params = load_departure_params(ROOT / "configs" / "drivers.yaml")
    assert params == DepartureParams(bias_minutes=0.0, std_minutes=30.0)


def test_no_noise_declares_true_departure():
    params = DepartureParams(bias_minutes=0.0, std_minutes=0.0)
    rng = np.random.default_rng(0)
    assert declare_departure(10, 50, 15, params, rng) == 50


def test_bias_is_converted_to_steps():
    # +30 min de biais, pas de 15 min -> +2 pas
    params = DepartureParams(bias_minutes=30.0, std_minutes=0.0)
    assert declare_departure(10, 50, 15, params, np.random.default_rng(0)) == 52


def test_declared_departure_is_after_arrival():
    # biais très négatif : on ne peut pas déclarer un départ avant l'arrivée
    params = DepartureParams(bias_minutes=-10_000, std_minutes=0.0)
    assert declare_departure(10, 12, 15, params, np.random.default_rng(0)) == 11


def test_declared_departure_capped_at_end_of_simulation():
    params = DepartureParams(bias_minutes=10_000, std_minutes=0.0)
    assert declare_departure(10, 50, 15, params, np.random.default_rng(0), max_step=96) == 96


def test_noise_is_centered():
    # sans biais, la moyenne des écarts déclarés − réels est ≈ 0
    params = DepartureParams(bias_minutes=0.0, std_minutes=30.0)
    rng = np.random.default_rng(1)
    gaps = [declare_departure(10, 50, 15, params, rng) - 50 for _ in range(5_000)]
    assert np.mean(gaps) == pytest.approx(0.0, abs=0.1)


def test_negative_std_rejected():
    with pytest.raises(ValueError):
        DepartureParams(bias_minutes=0.0, std_minutes=-1.0)
