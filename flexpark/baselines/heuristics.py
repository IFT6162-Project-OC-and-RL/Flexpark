
import math

import ev2gym.baselines.heuristics as ev2gym_h
import numpy as np


class _Policy:

    def __init__(self, offer: str = "none"):
        assert offer in ("none", "all"), offer
        self.offer = offer

    @property
    def name(self) -> str:
        return f"{type(self).__name__} + offre {self.offer}"

    def _offers(self, env) -> np.ndarray:
        # > 0 : proposer le contrat ; seul le signe compte
        return np.full(env.n_ports, 1.0 if self.offer == "all" else -1.0)

    def act(self, env) -> np.ndarray:
        return np.concatenate([self._offers(env), self.powers(env)])

    def powers(self, env) -> np.ndarray:
        raise NotImplementedError


class EV2GymHeuristic(_Policy):


    def __init__(self, heuristic_cls, short_name: str, offer: str = "none", departure: str = "declared"):
        super().__init__(offer)
        assert departure in ("declared", "true"), departure
        self.heuristic = heuristic_cls()
        self.short_name = short_name
        self.departure = departure

    @property
    def name(self) -> str:
        suffix = " [vrai départ]" if self.departure == "true" else ""
        return f"{self.short_name}{suffix} + offre {self.offer}"

    def powers(self, env) -> np.ndarray:
        evs = [ev for ev in env.port_evs() if ev is not None]
        if self.departure == "true":
            return np.asarray(self.heuristic.get_action(env.ev2gym), dtype=float)

        true_departures = [ev.time_of_departure for ev in evs]
        try:
            for ev in evs:
                ev.time_of_departure = ev.flex_declared_departure    # ce que l'opérateur sait
            return np.asarray(self.heuristic.get_action(env.ev2gym), dtype=float)
        finally:                                                     # toujours remettre la vraie valeur
            for ev, t_dep in zip(evs, true_departures):
                ev.time_of_departure = t_dep


class AFAP(EV2GymHeuristic):
    #EV2Gym : charger à fond dès que possible (As Fast As Possible).
    def __init__(self, offer: str = "none"):
        super().__init__(ev2gym_h.ChargeAsFastAsPossible, "AFAP", offer)


class AFAPToTarget(EV2GymHeuristic):
    #EV2Gym : à fond, mais s'arrête à la capacité désirée (desired_capacity)."""

    def __init__(self, offer: str = "none"):
        super().__init__(ev2gym_h.ChargeAsFastAsPossibleToDesiredCapacity, "AFAP-cible", offer)


class ALAP(EV2GymHeuristic):
    #As Late As Possible (EV2Gym) : attendre, puis charger à fond juste à temps
    #pour remplir la batterie avant le départ.

    def __init__(self, offer: str = "none", departure: str = "declared"):
        super().__init__(ev2gym_h.ChargeAsLateAsPossible, "ALAP", offer, departure)


class PriceAware(_Policy):
    #Recharge intelligente avec une règle simple, VE par VE.

    #Pour chaque VE, avec le temps restant τ jusqu'au départ DÉCLARÉ :
    #  1. Urgence  : s'il faut au moins τ − 1 pas à pleine puissance pour
    #                atteindre E*, on charge à fond (tenir la garantie d'abord).
    #  2. Bon prix : si le prix actuel est parmi les 30 % les plus bas d'ici le
    #                départ, on charge à fond.
    #  3. V2G      : si le contrat le permet, que le prix est parmi les 20 % les
    #                plus hauts, et qu'on aura encore le temps de recharger
    #                ensuite, on décharge à fond.
    #  4. Sinon on attend (puissance 0).

    def __init__(self, offer: str = "none", low_q: float = 0.3, high_q: float = 0.8, margin: int = 1):
        super().__init__(offer)
        self.low_q, self.high_q, self.margin = low_q, high_q, margin

    def powers(self, env) -> np.ndarray:
        sim, t = env.ev2gym, env.ev2gym.current_step
        out = np.zeros(env.n_ports)

        for i, ev in enumerate(env.port_evs()):
            if ev is None:
                continue
            cs = env.port_station(i)

            # Contrat encore indécis (VE qui vient d'arriver) : prudence, on
            # raisonne comme sous c0 (garantie totale, pas de V2G).
            pending = ev.flex_contract is None
            target = ev.flex_e_star_c0 if pending else ev.flex_e_guaranteed
            v2g = (not pending) and ev.flex_contract.v2g_allowed

            tau = max(ev.flex_declared_departure - t, 1)               # pas restants (déclarés)
            e_step = min(cs.get_max_power(), ev.max_ac_charge_power) * env.dt_hours
            e_dis_step = min(abs(cs.get_min_power()), abs(ev.max_discharge_power)) * env.dt_hours
            missing = target - ev.current_capacity
            steps_needed = math.ceil(max(missing, 0.0) / e_step)

            prices = np.abs(sim.charge_prices[cs.id, t: t + tau])
            price_now = prices[0]

            if steps_needed >= tau - self.margin:                       #  urgence
                out[i] = 1.0
            elif price_now <= np.quantile(prices, self.low_q):          # bon prix
                out[i] = 1.0
            elif (v2g and price_now >= np.quantile(prices, self.high_q)  # 3. V2G
                  and math.ceil(max(missing + e_dis_step, 0.0) / e_step) < tau - 2 * self.margin):
                out[i] = -1.0
        return out


def all_heuristics() -> list:

    return [
        AFAP("none"), AFAP("all"),
        AFAPToTarget("none"),
        ALAP("none"), ALAP("none", departure="true"),
        PriceAware("none"), PriceAware("all"),
    ]
