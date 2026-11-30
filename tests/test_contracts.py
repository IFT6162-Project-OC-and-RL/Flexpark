"""Tests des contrats, des garanties et des tarifs."""

from flexpark.envir.contracts import requested_energy


def test_requested_energy_normal_case():
    # arrive avec 20 kWh, veut 50 kWh -> demande 30 kWh
    assert requested_energy(e_arrival=20, e_desired=50) == 30


def test_requested_energy_already_full():
    # EV2Gym peut tirer E^arr > cible : la demande est nulle, pas négative
    assert requested_energy(e_arrival=45, e_desired=40) == 0


import dataclasses

import pytest

from flexpark.envir.contracts import Contract


def test_contract_valid_creation():
    c = Contract(name="c", discount=0.15, guarantee=0.8, v2g_allowed=True)
    assert (c.discount, c.guarantee, c.v2g_allowed) == (0.15, 0.8, True)


@pytest.mark.parametrize(
    "delta, rho",
    [(-0.1, 0.8),   # rabais négatif
     (1.0, 0.8),    # rabais de 100 % (exclu : intervalle ouvert)
     (0.1, 1.2),    # garantie > 100 %
     (0.1, -0.1)],  # garantie négative
)
def test_contract_invalid_parameters(delta, rho):
    with pytest.raises(ValueError):
        Contract("bad", delta, rho, True)


def test_contract_boundaries_accepted():
    Contract("c0", 0.0, 1.0, False)   # δ = 0 et ρ = 1 sont permis
    Contract("x", 0.5, 0.0, True)     # ρ = 0 est permis


def test_contract_is_immutable():
    c = Contract("c", 0.15, 0.8, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.discount = 0.5


def test_guaranteed_energy_default_contract():
    # c0 (ρ = 1) : E* = E^arr + E^req = 20 + 30
    c0 = Contract("c0", 0.0, 1.0, False)
    assert c0.guaranteed_energy(e_arrival=20, e_requested=30) == pytest.approx(50)


def test_guaranteed_energy_flexible_contract():
    # c (ρ = 0.8) : E* = 20 + 0.8 * 30 = 44
    c = Contract("c", 0.15, 0.8, True)
    assert c.guaranteed_energy(e_arrival=20, e_requested=30) == pytest.approx(44)


def test_flexible_never_guarantees_more_than_default():
    c0 = Contract("c0", 0.0, 1.0, False)
    for rho in (0.0, 0.5, 1.0):
        c = Contract("c", 0.15, rho, True)
        assert c.guaranteed_energy(10, 40) <= c0.guaranteed_energy(10, 40)


def test_price_flexible_contract():
    # π^ch (1 − δ) = 0.40 * 0.85
    c = Contract("c", 0.15, 0.8, True)
    assert c.price(base_price=0.40) == pytest.approx(0.34)


def test_price_default_contract_is_full_price():
    c0 = Contract("c0", 0.0, 1.0, False)
    assert c0.price(base_price=0.40) == pytest.approx(0.40)


from flexpark.envir.contracts import default_contract, flexible_contract


def test_default_contract_values():
    c0 = default_contract()
    assert (c0.discount, c0.guarantee, c0.v2g_allowed) == (0.0, 1.0, False)


def test_flexible_contract_default_values():
    c = flexible_contract()
    assert (c.discount, c.guarantee, c.v2g_allowed) == (0.15, 0.8, True)


def test_flexible_contract_custom_values():
    c = flexible_contract(discount=0.10, guarantee=0.5)
    assert (c.discount, c.guarantee) == (0.10, 0.5)
