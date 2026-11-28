"""Contrôleur clairvoyant à modèle linéaire, limité au contrat standard.

Il connaît les profils futurs et les départs réels mais exécute un modèle
approximatif soumis à projection. Ni son profit réalisé ni `plan_value`
ne sont des bornes supérieures certifiées du problème EV2Gym.
"""

from __future__ import annotations

import numpy as np
import warnings

from flexpark.baselines.heuristics import _Policy
from flexpark.baselines.lp_model import solve_charging_lp
from flexpark.baselines.mpc import _limits, ev_input, to_action


class Oracle(_Policy):

    def __init__(self, offer: str = "none"):
        if offer != "none":
            raise ValueError("L'oracle n'est défini que pour offer='none' (voir la docstring du module).")
        super().__init__(offer)
        self.plan_value = None
        self.solver_failures = 0

    @property
    def name(self) -> str:
        return "Oracle (avenir connu) + offre none"

    def powers(self, env) -> np.ndarray:
        sim = env.ev2gym
        t, T = sim.current_step, env.simulation_length
        K = T - t
        if t == 0:
            self.plan_value = 0.0
        evs, port_of = [], {}

        # VE branchés : état actuel, VRAI départ
        present = set()
        for i, ev in enumerate(env.port_evs()):
            if ev is None:
                continue
            key = (ev.location, ev.id, ev.time_of_arrival)
            present.add(key)
            port_of[key] = i
            contract = ev.flex_contract if ev.flex_contract is not None else env.default
            evs.append(ev_input(env, ev, env.port_station(i), key=key, t=t, start=0, departure=ev.time_of_departure,
                                K=K, margin=0, e_now=float(ev.current_capacity), contract=contract))

        # VE futurs : connus de l'oracle seulement (profils de la journée générés par EV2Gym)
        for ev in sim.EVs_profiles:
            key = (ev.location, ev.id, ev.time_of_arrival)
            if key in present or ev.time_of_arrival <= t or ev.time_of_arrival >= T:
                continue
            cs = sim.charging_stations[ev.location]
            evs.append(ev_input(env, ev, cs, key=key, t=t, start=ev.time_of_arrival - t,
                                departure=ev.time_of_departure, K=K, margin=0,
                                e_now=float(ev.battery_capacity_at_arrival), contract=env.default))

        if not evs:
            return np.zeros(env.n_ports)
        cs0 = sim.charging_stations[0].id
        p_buy = (-sim.charge_prices[cs0, t:T])
        p_sell = (sim.discharge_prices[cs0, t:T])
        up, lo = _limits(env, t, K)
        try:
            plans, value = solve_charging_lp(evs, p_buy, p_sell, up, lo, env.dt_hours, env.battery_wear, env.penalty)
        except RuntimeError as exc:
            self.solver_failures += 1
            self.plan_value = None
            warnings.warn(f"Clairvoyant solve failed; target-charge fallback: {exc}", RuntimeWarning)
            return np.array([float(ev is not None and ev.current_capacity < ev.flex_e_guaranteed)
                             for ev in env.port_evs()])
        if t == 0:
            self.plan_value = value
        first = np.zeros(env.n_ports)
        for key, i in port_of.items():
            first[i] = plans[key][0]
        return to_action(env, first)
