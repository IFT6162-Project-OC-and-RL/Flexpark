"""Commande prédictive utilisant les prix connus et les départs annoncés, avec marge de sécurité.
Seule la première décision du plan est appliquée avant la réoptimisation."""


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
    """Renvoie les rendements EV2Gym au courant maximal admissible de chaque sens.
    Accepte un rendement constant ou une table de rendements par courant."""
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
    # Les garanties restantes sont réglées au dernier pas de décision.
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
    """Convertit les puissances côté batterie (kW) en commandes de borne dans [-1, 1].
    L'inversion du rendement est nominale ; le ralentissement de charge reste approximatif."""
    a = np.zeros(env.n_ports)
    for i, ev in enumerate(env.port_evs()):
        if ev is None:
            continue
        cs = env.port_station(i)
        eta_ch, eta_dis = efficiencies(ev, cs)
        p = plan_kw[i]
        a[i] = (p / eta_ch) / cs.get_max_power() if p >= 0 else (p / eta_dis) / abs(cs.get_min_power())
    return np.clip(a, -1.0, 1.0)


def plan_inputs(env, K: int, margin: int, overrides: dict | None = None) -> list[EVPlanInput]:
    """Construit les données du plan sur K pas à partir des véhicules présents.
    Les contrats fournis dans overrides remplacent temporairement ceux des ports concernés."""
    t, overrides = env.ev2gym.current_step, overrides or {}
    evs = []
    for i, ev in enumerate(env.port_evs()):
        if ev is None:
            continue
        contract = overrides.get(i, ev.flex_contract if ev.flex_contract is not None else env.default)
        evs.append(ev_input(env, ev, env.port_station(i), key=i, t=t, start=0,
                            departure=ev.flex_declared_departure, K=K, margin=margin,
                            e_now=float(ev.current_capacity), contract=contract))
    return evs


def solve_plan(env, evs: list[EVPlanInput], K: int, penalty: float | None = None) -> tuple[dict, float]:
    """Résout le plan sur les prix et limites réseau des K prochains pas : ({port: kW par pas}, profit du modèle)."""
    t = env.ev2gym.current_step
    cs0 = env.ev2gym.charging_stations[0].id
    p_buy = (-env.ev2gym.charge_prices[cs0, t:t + K])
    p_sell = (env.ev2gym.discharge_prices[cs0, t:t + K])
    up, lo = _limits(env, t, K)
    return solve_charging_lp(evs, p_buy, p_sell, up, lo, env.dt_hours, env.battery_wear,
                             penalty if penalty is not None else env.penalty)


class MPC(_Policy):
    """MPC sur le départ annoncé. offer : "none", "all" ou "rule26" (comme les heuristiques)."""

    def __init__(self, offer: str = "none", horizon: int = 48, margin_steps: int = 2, penalty_weight: float | None = None):
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if not isinstance(margin_steps, int) or margin_steps < 0:
            raise ValueError("margin_steps must be a nonnegative integer")
        if penalty_weight is not None and (not np.isfinite(penalty_weight) or penalty_weight < 0):
            raise ValueError("penalty_weight must be finite and nonnegative")
        super().__init__(offer)
        self.horizon, self.margin, self.penalty_weight = horizon, margin_steps, penalty_weight
        self.rule_horizon, self.rule_margin = horizon, margin_steps      # la règle 26 utilise le même modèle
        self.solver_failures = 0

    @property
    def name(self) -> str:
        return f"MPC + offre {self.offer}"

    def powers(self, env) -> np.ndarray:
        t, T = env.ev2gym.current_step, env.simulation_length
        K = max(1, min(self.horizon, T - t))
        # contrat encore indécis (VE qui vient d'arriver) : on raisonne comme sous c0 (prudence)
        evs = plan_inputs(env, K, self.margin)
        if not evs:
            return np.zeros(env.n_ports)
        try:
            plans, _ = solve_plan(env, evs, K, self.penalty_weight)
        except RuntimeError as exc:
            self.solver_failures += 1
            warnings.warn(f"MPC solve failed; target-charge fallback: {exc}", RuntimeWarning)
            return np.array([float(ev is not None and ev.current_capacity < ev.flex_e_guaranteed)
                             for ev in env.port_evs()])
        first = np.zeros(env.n_ports)
        for ev in evs:
            first[ev.key] = plans[ev.key][0]
        return to_action(env, first)
