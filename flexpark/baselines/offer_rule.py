"""Applique l'équation 26 : proposer le contrat si V > δ π E_req.
V est le gain marginal estimé par deux plans MPC, hors rabais et sans futures arrivées."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from flexpark.baselines.mpc import plan_inputs, solve_plan


def discount_cost(env, ev) -> float:
    """Membre de gauche de (26) : δ π^ch E^req, le rabais cédé au conducteur (€)."""
    return env.flexible.discount * env.base_price * ev.flex_e_req


def flexibility_value(env, port: int, horizon: int = 48, margin: int = 2,
                      penalty: float | None = None) -> float:
    """V_ij(c) : gain de profit du modèle (€), hors rabais, si le VE du port passe de c0 à c."""
    ev = env.port_evs()[port]
    if ev is None:
        raise ValueError(f"no EV at port {port}")
    t, T = env.ev2gym.current_step, env.simulation_length
    stay = ev.flex_declared_departure - t + 1
    gross = replace(env.flexible, name="c_brut", discount=0.0)

    def value_over(K: int) -> float:
        _, v_c0 = solve_plan(env, plan_inputs(env, K, margin, overrides={port: env.default}), K, penalty)
        _, v_c = solve_plan(env, plan_inputs(env, K, margin, overrides={port: gross}), K, penalty)
        return v_c - v_c0

    K_short = max(1, min(T - t, horizon))
    K_full = max(1, min(T - t, max(horizon, stay)))       # tout le séjour annoncé
    try:
        return value_over(K_full)
    except RuntimeError:
        if K_full == K_short:
            raise
        return value_over(K_short)                         # MILP trop long : repli sur l'horizon du MPC


def rule26_offers(env, horizon: int = 48, margin: int = 2, log: list | None = None) -> np.ndarray:
    """Décisions d'offre (> 0 : proposer) pour les VE dont le contrat est encore à décider."""
    offers = np.full(env.n_ports, -1.0)
    for i, ev in enumerate(env.port_evs()):
        if ev is None or ev.flex_contract is not None:      # port vide ou contrat déjà fixé
            continue
        cost = discount_cost(env, ev)
        try:
            value = flexibility_value(env, i, horizon, margin)
        except RuntimeError:                                 # solveur en échec : on n'offre pas
            value = float("nan")
        offer = bool(np.isfinite(value) and value > cost)
        offers[i] = 1.0 if offer else -1.0
        if log is not None:
            log.append({"t": int(env.ev2gym.current_step), "ev": int(ev.flex_id), "e_req": float(ev.flex_e_req),
                        "value": float(value), "cost": float(cost), "offer": offer})
    return offers
