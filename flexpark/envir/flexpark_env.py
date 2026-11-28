import os
import tempfile
from copy import deepcopy

import ev2gym
import yaml

import gymnasium as gym
import numpy as np
from ev2gym.models.ev2gym_env import EV2Gym

from flexpark.envir.contracts import default_contract, flexible_contract, requested_energy
from flexpark.envir.drivers import (
    acceptance_probability,
    declare_departure,
    load_departure_params,
    load_driver_params,
)
from flexpark.envir.observation import build_observation, observation_size
from flexpark.envir.safety import project_actions


def make_ev2gym_config(cfg: dict) -> str:
    
    cfg = dict(cfg) 

    if "ev_specs_file" in cfg:
        data_dir = os.path.join(os.path.dirname(ev2gym.__file__), "data")
        # basename : accepte aussi un ancien chemin du type ./ev2gym/data/xxx.json
        cfg["ev_specs_file"] = os.path.join(data_dir, os.path.basename(cfg["ev_specs_file"]))

    # delete=False : le fichier doit survivre à la fermeture, car EV2Gym
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
        return f.name



def _load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a nonempty YAML mapping: {path}")
    return cfg


class FlexParkEnv(gym.Env):

    def __init__(self, config_path: str, drivers_path: str, reveal_true_departure: bool = False):
        # reveal_true_departure : si True, l'observation donne le VRAI départ au lieu du départ déclare
        super().__init__()
        self.reveal_true_departure = reveal_true_departure

        cfg = _load_yaml(config_path)
        drivers_cfg = _load_yaml(drivers_path)

        # parametre de la fonction objectifs
        self.base_price = float(cfg["flexpark"]["base_price"])      # π^ch, terme (a)
        self.battery_wear = float(cfg["flexpark"]["battery_wear"])  # κ, terme (d)
        self.penalty = float(cfg["flexpark"]["penalty"])            # λ, terme (e)

        if not np.isfinite(self.base_price) or self.base_price <= 0:
            raise ValueError("base_price must be finite and strictly positive")
        if any(not np.isfinite(x) or x < 0 for x in (self.battery_wear, self.penalty)):
            raise ValueError("battery_wear and penalty must be finite and nonnegative")

        self.flexible = flexible_contract(
            discount=float(drivers_cfg["contract"]["discount"]),
            guarantee=float(drivers_cfg["contract"]["guarantee"]),
        )
        self.driver_params = load_driver_params(drivers_path)
        self.departure_params = load_departure_params(drivers_path)

        # il ne calcule que (c) − (b) ; l'observation
        #    est la notre 
        self._ev2gym_config = make_ev2gym_config(cfg)
        self.ev2gym = EV2Gym(
            config_file=self._ev2gym_config,
            state_function=etat_vide,       
            reward_function=profit_reseau,   # EV2Gym ne renvoie que (c) − (b)
        )

        self.n_ports = self.ev2gym.number_of_ports
        self.timescale = self.ev2gym.timescale                 
        self.simulation_length = self.ev2gym.simulation_length 

        self.dt_hours = self.timescale / 60                    # durée d'un pas en heures

        
        # (borne 0 port 0, borne 0 port 1, ..., borne 1 port 0, ...)
        self._port_station = [cs for cs in self.ev2gym.charging_stations for _ in range(cs.n_ports)]

        # Action : [offres (N) | puissances (N)], toutes dans [-1, 1]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2 * self.n_ports,), dtype=np.float32)
        # Observation : voir observation.py
        size = observation_size(self.n_ports)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)

        self.default = default_contract()                      # c0, utilisé si refus ou pas d'offre
        self._ev_counter = 0                                   # identifiant unique des VE de la journée
        self.rng = np.random.default_rng()

    def close(self) -> None:
        if os.path.exists(self._ev2gym_config):
            os.remove(self._ev2gym_config)


    def port_evs(self) -> list:
        # VE branché sur chaque port (None si vide), dans l'ordre des actions.
        return [ev for cs in self.ev2gym.charging_stations for ev in cs.evs_connected]

    def port_station(self, i: int):
        # Borne (objet EV2Gym) du port i
        return self._port_station[i]


    def reset(self, seed=None, options=None):
        # Nouvelle journee
        
        super().reset(seed=seed)
        self.ev2gym.reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self._ev_counter = 0

        events = []
        self._register_new_evs(events)        # aucun VE au début en pratique
        return build_observation(self), {"events": events}

    def _register_new_evs(self, events: list) -> None:
        #prépare chaque VE qui vient d'arriver (pas encore vu par notre environnment).

        #on attache nos informations directement sur l'objet VE d'EV2Gym : elles
        #voyagent ainsi avec lui jusqu'à son départ.

        #tous les tirages aléatoires du conducteur sont faits ICI, pour tous les
        #VE, qu'on leur fasse une offre ou non : ξ (acceptation) et t̂_dep. Une
        #politique qui propose et une qui ne propose pas voient donc exactement
        #les mêmes conducteurs (comparaison équitable).
        
        for ev in self.port_evs():
            if ev is None or hasattr(ev, "flex_id"):
                continue
            ev.flex_id = self._ev_counter
            self._ev_counter += 1

            ev.flex_e_req = requested_energy(ev.battery_capacity_at_arrival, ev.desired_capacity)
            ev.flex_e_star_c0 = self.default.guaranteed_energy(ev.battery_capacity_at_arrival, ev.flex_e_req)
            ev.flex_declared_departure = declare_departure(
                ev.time_of_arrival, ev.time_of_departure, self.timescale,
                self.departure_params, self.rng, max_step=self.simulation_length,
            )
            ev.flex_xi = self.rng.random()             # tirage uniforme pour l'acceptation

            ev.flex_contract = None                    #  offre pas encore décidée
            ev.flex_offered = False
            ev.flex_accepted = False
            ev.flex_p_accept = 0.0
            ev.flex_e_guaranteed = ev.flex_e_star_c0
            
            ev.flex_session = {"payment": 0.0, "discount": 0.0, "grid": 0.0,
                               "wear": 0.0, "v2g_kwh": 0.0, "charged_kwh": 0.0}

            events.append({
                "type": "arrival", "ev": ev.flex_id, "t": self.ev2gym.current_step,
                "port": self._port_index(ev),
                "e_arrival": float(ev.battery_capacity_at_arrival), "e_req": float(ev.flex_e_req),
                "declared_departure": int(ev.flex_declared_departure),
            })

    def _port_index(self, ev) -> int:
        return next(i for i, e in enumerate(self.port_evs()) if e is ev)


    def _decide_contracts(self, offers: np.ndarray, events: list) -> None:
        # pour chaque VE en attente : offre o -> réponse a -> contrat 

        # offre > 0 : on propose le contrat flexible c.
      

        for i, ev in enumerate(self.port_evs()):
            if ev is None or ev.flex_contract is not None:
                continue
            ev.flex_offered = bool(offers[i] > 0)
            if ev.flex_offered:
                ev.flex_p_accept = acceptance_probability(
                    self.flexible, self.base_price, ev.flex_e_req, self.driver_params)
                ev.flex_accepted = bool(ev.flex_xi < ev.flex_p_accept)

            ev.flex_contract = self.flexible if ev.flex_accepted else self.default   # v = o · a
            ev.flex_e_guaranteed = ev.flex_contract.guaranteed_energy(
                ev.battery_capacity_at_arrival, ev.flex_e_req)                     

            events.append({
                "type": "contract", "ev": ev.flex_id, "t": self.ev2gym.current_step,
                "offered": ev.flex_offered, "p_accept": float(ev.flex_p_accept),
                "accepted": ev.flex_accepted, "contract": ev.flex_contract.name,
                "e_guaranteed": float(ev.flex_e_guaranteed),
            })


    def _safe_powers(self, powers: np.ndarray) -> np.ndarray:
        
        sim, t = self.ev2gym, self.ev2gym.current_step
        evs = self.port_evs()
        present = np.array([ev is not None for ev in evs])
        v2g = np.array([ev is not None and ev.flex_contract.v2g_allowed for ev in evs])
        ev_ch = np.array([ev.max_ac_charge_power if ev is not None else 0.0 for ev in evs])
        ev_dis = np.array([abs(ev.max_discharge_power) if ev is not None else 0.0 for ev in evs])
        port_ch = np.array([cs.get_max_power() for cs in self._port_station])
        port_dis = np.array([abs(cs.get_min_power()) for cs in self._port_station])
        port_tr = np.array([cs.connected_transformer for cs in self._port_station])

        # Puissance laissée aux VE = limite du transformateur − charges fixes
        fixed = np.array([tr.inflexible_load[t] + tr.solar_power[t] for tr in sim.transformers])
        tr_upper = np.array([tr.max_power[t] for tr in sim.transformers]) - fixed
        tr_lower = np.array([tr.min_power[t] for tr in sim.transformers]) - fixed

        safe = project_actions(powers, present, v2g, ev_ch, ev_dis, port_ch, port_dis,
                               port_tr, tr_upper, tr_lower)
        # Exceptional fixed-load/PV overload: preview the actual simulator physics
        # on copies (including efficiency, taper, SoC and shared station limits).
        for w in range(len(tr_upper)):
            if tr_lower[w] <= 0 <= tr_upper[w]:
                continue
            indices = np.flatnonzero(port_tr == w)
            sign = -1.0 if tr_upper[w] < 0 else 1.0
            rated = port_dis if sign < 0 else port_ch
            maximum = ev_dis if sign < 0 else ev_ch
            cap = np.divide(maximum, rated, out=np.zeros_like(maximum), where=rated > 0)
            cap = np.minimum(cap, 1.0) * present
            if sign < 0:
                cap *= v2g
            target = (tr_upper[w] if sign < 0 else tr_lower[w])
            # Keep a small interior margin when there is room.
            target += sign * min(1e-4, (tr_upper[w] - tr_lower[w]) / 2)
            stations = [cs for cs in sim.charging_stations if cs.connected_transformer == w]
            def preview(fraction):
                candidate = safe.copy()
                candidate[indices] = sign * cap[indices] * fraction
                power = 0.0
                for cs in stations:
                    station_indices = [i for i, obj in enumerate(self._port_station) if obj is cs]
                    trial = deepcopy(cs)
                    trial.step(candidate[station_indices].copy(), 0.0, 0.0)
                    power += trial.current_power_output
                return candidate, power
            best, maximum_power = preview(1.0)
            if sign * maximum_power >= sign * target:
                left, right = 0.0, 1.0
                best_error = abs(maximum_power - target)
                for _ in range(32):
                    middle = (left + right) / 2
                    candidate, predicted = preview(middle)
                    if abs(predicted - target) < best_error:
                        best, best_error = candidate, abs(predicted - target)
                    if sign * predicted < sign * target:
                        left = middle
                    else:
                        right = middle
            safe[indices] = best[indices]
        return safe

    def step(self, action):
        #Un pas de 15 minutes.

        #1. contrats des VE arrives au pas precedent
        #2. projection de sécurité des puissances
        #3. EV2Gym fait la physique et renvoie (c) − (b)
        #4. on ajoute (a) paiement et (d) usure, VE par VE
        #5. coût U_t (éq. 24) pour les VE qui partent
        #6. nouvelles arrivées, observation
        
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape {self.action_space.shape}, got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("Action must contain only finite values")
        action = np.clip(action, -1.0, 1.0)
        offers, powers = action[:self.n_ports], action[self.n_ports:]
        sim, t = self.ev2gym, self.ev2gym.current_step
        events = []

        self._decide_contracts(offers, events)

        safe = self._safe_powers(powers)

        # charger pendant ce pas (y compris ceux qui partiront à la fin du pas).
        active = [ev for ev in self.port_evs() if ev is not None]

        # grid = (c) − (b) via profit_reseau
        _, grid, terminated, truncated, _ = sim.step(safe)

        
        payment = wear = 0.0
        for ev in active:
            e = ev.current_energy
            price = ev.flex_contract.price(self.base_price)
            pay = price * e                                         # (a)  π(1 − δv)·e
            w = self.battery_wear * abs(e)                          # (d)  κ·|e|
            payment += pay
            wear += w

            s = ev.flex_session
            s["payment"] += pay
            s["discount"] += (self.base_price - price) * e          # ce que le rabais a coûté
            s["wear"] += w
            cs = ev.location
            s["grid"] += (sim.charge_prices[cs, t] * e if e > 0
                          else sim.discharge_prices[cs, t] * -e)    # part du VE dans (c) − (b)
            s["charged_kwh"] += max(e, 0.0)
            s["v2g_kwh"] += max(-e, 0.0)

        reward = grid + payment - wear                              # r_t

        #  cout U_t : énergie garantie non livrée aux VE qui partent
        leaving = list(sim.departing_evs)
        if terminated:                                             
            leaving += [ev for ev in self.port_evs() if ev is not None and ev in active]
        cost = 0.0
        for ev in leaving:
            missing = max(0.0, ev.flex_e_guaranteed - ev.current_capacity)
            cost += missing
            s = ev.flex_session
            events.append({
                "type": "departure", "ev": ev.flex_id, "t": t,
                "contract": ev.flex_contract.name,
                "e_guaranteed": float(ev.flex_e_guaranteed),
                "e_departure": float(ev.current_capacity),
                "missing_kwh": float(missing), "penalty": float(self.penalty * missing),
                "declared_departure": int(ev.flex_declared_departure),
                "true_departure": int(ev.time_of_departure),
                **{k: float(v) for k, v in s.items()},
                "profit": float(s["payment"] + s["grid"] - s["wear"] - self.penalty * missing),
            })

        if not (terminated or truncated):
            self._register_new_evs(events)

        info = {
            "cost": float(cost),                                    # U_t en kWh
            "terms": {"payment": float(payment), "grid": float(grid), "wear": float(wear),
                      "penalty": float(self.penalty * cost)},
            "overload_kw": float(sum(tr.get_how_overloaded() for tr in sim.transformers)),
            "network_violation_kw": float(sum(
                max(tr.current_power - tr.max_power[t], tr.min_power[t] - tr.current_power, 0.0)
                for tr in sim.transformers)),
            "events": events,
        }
        return (np.zeros(self.observation_space.shape, dtype=np.float32) if terminated or truncated
                else build_observation(self)), reward, terminated, truncated, info





def profit_reseau(env, total_costs, *args) -> float:
  
    return total_costs


def etat_vide(env, *args):
    # obervation factice pour EV2Gym : on construit la vraie observation ailleurs
    return np.zeros(1)
