"""Observation « avec horizon de prix » pour PPO (version 2).

Pourquoi
--------
L'observation de base (observation.py) ne donne à PPO que le prix actuel et la
moyenne de l'heure suivante. PriceAware, lui, regarde tous les prix jusqu'au
départ annoncé de chaque VE. PPO ne pouvait donc pas savoir qu'il valait mieux
attendre quelques heures pour charger moins cher.

Cette version enrichit l'information de PPO sans reproduire toutes les données
physiques ni les horizons variables consultés par PriceAware et le MPC :

  partie globale (2 + H)  [ t / T,
                            marge du transformateur / limite,
                            prix des H prochains pas / π^ch   (H = 48 : 12 h) ]

  par port (6)            [ présent, en attente, manque (E* − E)/capacité,
                            temps avant le départ ANNONCÉ / T, V2G permis,
                            urgence = pas nécessaires à pleine puissance / pas restants ]

« urgence » vaut ~1 quand il faut charger à fond dès maintenant pour tenir la
garantie : c'est l'information que PriceAware utilise pour sa règle d'urgence.

Taille : 2 + H + 6·N  (110 pour H = 48 et N = 10).
"""

from __future__ import annotations

import math

import numpy as np

HORIZON = 48                 # 48 pas de 15 min = 12 h de prix
GLOBAL_SIZE = 2 + HORIZON
PORT_FEATURES = 6


def observation_size(n_ports: int) -> int:
    return GLOBAL_SIZE + n_ports * PORT_FEATURES


def build_observation_horizon(fenv) -> np.ndarray:
    """Observation avec horizon de prix, à partir de n'importe quel FlexParkEnv."""
    sim = fenv.ev2gym
    t, T = sim.current_step, sim.simulation_length
    t_idx = min(t, T - 1)

    # --- partie globale ---
    tr = sim.transformers[0]
    fixed = tr.inflexible_load[t_idx] + tr.solar_power[t_idx]
    headroom = (tr.max_power[t_idx] - fixed) / max(abs(tr.max_power[t_idx]), 1e-6)
    prices = (-sim.charge_prices[0, t_idx:t_idx + HORIZON])
    if len(prices) < HORIZON:                                    # fin d'épisode : on répète le dernier prix
        prices = np.pad(prices, (0, HORIZON - len(prices)), mode="edge")
    global_part = np.concatenate([[t / T, headroom], prices / fenv.base_price])

    # --- un bloc par port ---
    ports = np.zeros((fenv.n_ports, PORT_FEATURES))
    for i, ev in enumerate(fenv.port_evs()):
        if ev is None:
            continue
        cs = fenv.port_station(i)
        pending = ev.flex_contract is None
        e_star = ev.flex_e_star_c0 if pending else ev.flex_e_guaranteed
        v2g = 0.0 if pending else float(ev.flex_contract.v2g_allowed)
        departure = ev.time_of_departure if fenv.reveal_true_departure else ev.flex_declared_departure
        steps_left = max(departure - t, 1)
        e_step = min(cs.get_max_power(), ev.max_ac_charge_power) * fenv.dt_hours
        steps_needed = math.ceil(max(e_star - ev.current_capacity, 0.0) / e_step) if e_step > 0 else 0
        ports[i] = [
            1.0,
            float(pending),
            (e_star - ev.current_capacity) / ev.battery_capacity,
            (departure - t) / T,
            v2g,
            min(steps_needed / steps_left, 2.0),                 # plafonné à 2 (déjà en retard)
        ]

    return np.concatenate([global_part, ports.ravel()]).astype(np.float32)
