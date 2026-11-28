"""MPC à horizon glissant (contrôle prédictif).

À chaque pas de 15 min :
  1. on regarde les VE branchés : énergie, garantie E*, départ ANNONCÉ, contrat ;
  2. on prend les prix des H prochains pas (prix day-ahead, connus à l'avance) ;
  3. on résout le programme linéaire de lp_model.py sur cet horizon ;
  4. on applique SEULEMENT la première décision, puis on recommence au pas suivant.

L'étape 4 (boucle fermée) corrige les écarts entre le modèle linéaire et la vraie
physique d'EV2Gym (rendement < 1, ralentissement près de 100 %), et absorbe
les surprises (nouvelles arrivées, départ plus tôt qu'annoncé).

Ce que le MPC ne connaît PAS (comme l'agent PPO) : le vrai départ, les VE qui
vont arriver, la réponse future des conducteurs. Pour se protéger d'un départ
plus tôt qu'annoncé, il vise E* `margin_steps` pas AVANT le départ annoncé.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from flexpark.baselines.heuristics import _Policy
from ev2gym.models.ev import efficiency_at_current
from flexpark.envir.safety import _MARGIN
from flexpark.baselines.lp_model import EVPlanInput, solve_charging_lp


def _limits(env, t: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Puissance laissée aux VE par transformateur et par pas : limite − charges fixes."""
    trs = env.ev2gym.transformers
    up, lo = np.zeros((len(trs), K)), np.zeros((len(trs), K))
    for w, tr in enumerate(trs):
        for k in range(K):
            s = min(t + k, env.simulation_length - 1)
            fixed = tr.inflexible_load[s] + tr.solar_power[s]
            up[w, k] = tr.max_power[s] - fixed
            lo[w, k] = tr.min_power[s] - fixed
    ordinary = (up >= 0) & (lo <= 0)
    up[ordinary] *= 1 - _MARGIN
    lo[ordinary] *= 1 - _MARGIN
    return up, lo


def efficiencies(ev, cs) -> tuple[float, float]:
    """Rendements de charge et de décharge d'EV2Gym au courant de pleine puissance.

    EV2Gym donne le rendement soit comme un nombre, soit comme un dictionnaire
    {courant (A) : rendement (%)}. On le lit au courant correspondant à la
    puissance max (ex. 11 kW en 400 V triphasé ≈ 16 A) : ≈ 0,9 pour la plupart des VE.
    """
    volts = cs.voltage * math.sqrt(cs.phases) / 1000
    amps_ch = round(min(cs.get_max_power(), ev.max_ac_charge_power) / volts)
    amps_dis = round(min(abs(cs.get_min_power()), abs(ev.max_discharge_power)) / volts)
    read = efficiency_at_current
    return read(ev.charge_efficiency, amps_ch), read(ev.discharge_efficiency, amps_dis)


def taper_factor(ev, p_ch_battery: float, dt: float) -> float:
    """ρ du ralentissement CC-CV d'EV2Gym : au-dessus de transition_soc, l'écart à 100 %
    est multiplié par exp(−m · ΔSoC_max / (1 − SoC_tr)) à chaque pas de pleine charge."""
    tr = float(getattr(ev, "transition_soc", 1.0))
    if tr >= 1.0:
        return 0.0
    m = float(getattr(ev, "transition_soc_multiplier", 1.0))
    dsoc = p_ch_battery * dt / ev.battery_capacity
    return float(math.exp(-m * dsoc / (1.0 - tr)))


def ev_input(env, ev, cs, key, t: int, start: int, departure: int, K: int, margin: int, e_now: float,
             contract) -> EVPlanInput:
    """Traduit un VE d'EV2Gym en données pour le programme linéaire (puissances côté batterie)."""
    # The environment settles every remaining guarantee at the final actionable step.
    effective_departure = min(departure, env.simulation_length - 1)
    end = min(effective_departure - t, K - 1)
    in_horizon = effective_departure - t <= K - 1
    eta_ch, eta_dis = efficiencies(ev, cs)
    p_ch = eta_ch * min(cs.get_max_power(), ev.max_ac_charge_power)
    return EVPlanInput(
        key=key, start=start, end=max(end, start), e0=e_now,
        e_min=float(ev.min_battery_capacity), cap=float(ev.battery_capacity),
        p_ch=float(p_ch),
        p_dis=float(eta_dis * min(abs(cs.get_min_power()), abs(ev.max_discharge_power))) if contract.v2g_allowed else 0.0,
        taper=taper_factor(ev, p_ch, env.dt_hours),
        e_target=contract.guaranteed_energy(ev.battery_capacity_at_arrival,
                                            max(0.0, ev.desired_capacity - ev.battery_capacity_at_arrival)),
        target=max(start, end - margin) if in_horizon else None,
        price_driver=contract.price(env.base_price),
        transformer=int(cs.connected_transformer),
        eta_ch=eta_ch, eta_dis=eta_dis,
        station=int(cs.id), station_ch=float(cs.get_max_power()),
        station_dis=float(abs(cs.get_min_power())),
    )


def to_action(env, plan_kw: np.ndarray) -> np.ndarray:
    """Puissance côté batterie (kW) par port → commande [-1, 1] de la borne (convention EV2Gym).

    Both signs invert EV2Gym's battery-energy convention by dividing by efficiency.
    This is a nominal inverse; current-dependent efficiency and taper remain approximate.
    """
    a = np.zeros(env.n_ports)
    for i, ev in enumerate(env.port_evs()):
        if ev is None:
            continue
        cs = env.port_station(i)
        eta_ch, eta_dis = efficiencies(ev, cs)
        p = plan_kw[i]
        a[i] = (p / eta_ch) / cs.get_max_power() if p >= 0 else (p / eta_dis) / abs(cs.get_min_power())
    return np.clip(a, -1.0, 1.0)


class MPC(_Policy):
    """MPC sur le départ annoncé. offer : "none" ou "all" (comme les heuristiques)."""

    def __init__(self, offer: str = "none", horizon: int = 48, margin_steps: int = 2, penalty_weight: float | None = None):
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if not isinstance(margin_steps, int) or margin_steps < 0:
            raise ValueError("margin_steps must be a nonnegative integer")
        if penalty_weight is not None and (not np.isfinite(penalty_weight) or penalty_weight < 0):
            raise ValueError("penalty_weight must be finite and nonnegative")
        super().__init__(offer)
        self.horizon, self.margin, self.penalty_weight = horizon, margin_steps, penalty_weight
        self.solver_failures = 0

    @property
    def name(self) -> str:
        return f"MPC + offre {self.offer}"

    def powers(self, env) -> np.ndarray:
        t, T = env.ev2gym.current_step, env.simulation_length
        K = max(1, min(self.horizon, T - t))
        evs, ports = [], {}
        for i, ev in enumerate(env.port_evs()):
            if ev is None:
                continue
            # contrat encore indécis (VE qui vient d'arriver) : on raisonne comme sous c0 (prudence)
            contract = ev.flex_contract if ev.flex_contract is not None else env.default
            evs.append(ev_input(env, ev, env.port_station(i), key=i, t=t, start=0,
                                departure=ev.flex_declared_departure, K=K, margin=self.margin,
                                e_now=float(ev.current_capacity), contract=contract))
            ports[i] = True
        if not evs:
            return np.zeros(env.n_ports)
        cs0 = env.ev2gym.charging_stations[0].id
        p_buy = (-env.ev2gym.charge_prices[cs0, t:t + K])
        p_sell = (env.ev2gym.discharge_prices[cs0, t:t + K])
        up, lo = _limits(env, t, K)
        try:
            plans, _ = solve_charging_lp(evs, p_buy, p_sell, up, lo, env.dt_hours, env.battery_wear,
                                         self.penalty_weight if self.penalty_weight is not None else env.penalty)
        except RuntimeError as exc:
            self.solver_failures += 1
            warnings.warn(f"MPC solve failed; target-charge fallback: {exc}", RuntimeWarning)
            return np.array([float(ev is not None and ev.current_capacity < ev.flex_e_guaranteed)
                             for ev in env.port_evs()])
        first = np.zeros(env.n_ports)
        for i in ports:
            first[i] = plans[i][0]
        return to_action(env, first)
