
import math

import ev2gym.baselines.heuristics as ev2gym_h
import numpy as np


class _Policy:

    # "none" : personne ; "all" : tout le monde ; "rule26" : seulement si rentable (règle 26)
    OFFER_MODES = ("none", "all", "rule26")

    def __init__(self, offer: str = "none"):
        assert offer in self.OFFER_MODES, offer
        self.offer = offer
        self.rule_horizon, self.rule_margin = 48, 2       # modèle utilisé pour estimer V_ij(c)
        self.offer_log: list[dict] = []                   # décisions de la règle 26 (valeur, coût, offre)

    @property
    def name(self) -> str:
        return f"{type(self).__name__} + offre {self.offer}"

    def _offers(self, env) -> np.ndarray:
        # > 0 : proposer le contrat ; seul le signe compte
        if self.offer == "rule26":
            from flexpark.baselines.offer_rule import rule26_offers     # import tardif : évite un cycle avec mpc.py
            return rule26_offers(env, self.rule_horizon, self.rule_margin, log=self.offer_log)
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
    # Recharge à puissance maximale dès l’arrivée.
    def __init__(self, offer: str = "none"):
        super().__init__(ev2gym_h.ChargeAsFastAsPossible, "AFAP", offer)


class AFAPToTarget(EV2GymHeuristic):
    # Recharge à puissance maximale jusqu’à la capacité cible.

    def __init__(self, offer: str = "none"):
        super().__init__(ev2gym_h.ChargeAsFastAsPossibleToDesiredCapacity, "AFAP-cible", offer)


class ALAP(EV2GymHeuristic):
    # Retarde la recharge pour atteindre la cible au départ annoncé.

    def __init__(self, offer: str = "none", departure: str = "declared"):
        super().__init__(ev2gym_h.ChargeAsLateAsPossible, "ALAP", offer, departure)


class PriceAware(_Policy):
    # Priorise la garantie, puis arbitre la recharge et le V2G selon les quantiles de prix.
    # Le départ annoncé détermine l’horizon et la possibilité de recharger après décharge.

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

            # Utilise le contrat standard tant que l’offre n’est pas décidée.
            pending = ev.flex_contract is None
            target = ev.flex_e_star_c0 if pending else ev.flex_e_guaranteed
            v2g = (not pending) and ev.flex_contract.v2g_allowed

            tau = max(ev.flex_declared_departure - t, 1)               # pas restants (déclarés)
            e_step = min(cs.get_max_power(), ev.max_ac_charge_power) * env.dt_hours
            e_dis_step = min(abs(cs.get_min_power()), abs(ev.max_discharge_power)) * env.dt_hours
            missing = target - ev.current_capacity
            steps_needed = math.ceil(max(missing, 0.0) / e_step)

            prices = (-sim.charge_prices[cs.id, t: t + tau])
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
