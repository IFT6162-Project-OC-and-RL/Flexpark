"""Contract decisions and cash settlement around a raw EV2Gym simulator."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import yaml

from .contracts import Contract, default_contract, flexible_contract, requested_energy
from .dispatch import baseline_requests, dispatch_state, observe_dispatch, project, residual_requests
from .drivers import (
    acceptance_probability, declare_departure, load_departure_params,
    load_driver_params, sample_acceptance,
)
from .observation import observe
from .safety import TOL, Port, export_actions, limits_at, online_limits, schedule, storage_opportunity


@dataclass
class _Session:
    ev: object
    arrival_energy: float
    requested: float
    deadline: int
    contract: Contract
    pending: bool = True
    visit_id: int = 0
    arrival_step: int = 0
    net_energy: float = 0.0

    @property
    def guarantee(self):
        return self.contract.guaranteed_energy(self.arrival_energy, self.requested)


def settle_energy(energy, tariffs, buy_prices, sell_prices, wear_per_kwh):
    """Return separate cash flows from signed, realized EV2Gym kWh."""
    energy = np.asarray(energy, dtype=float)
    charge = np.maximum(energy, 0.0)
    export = np.maximum(-energy, 0.0)
    return {
        "driver_revenue": float(np.dot(energy, tariffs)),  # negative energy is refunded
        "grid_purchase_cost": float(np.dot(charge, buy_prices)),
        "grid_sale_revenue": float(np.dot(export, sell_prices)),
        "wear_cost": float(wear_per_kwh * (charge.sum() + export.sum())),
        "charged_kwh": float(charge.sum()),
        "discharged_kwh": float(export.sum()),
    }


def _efficiencies(spec):
    if isinstance(spec, dict):
        # EV2Gym uses a one-percent fallback for missing current levels.
        values = [0.01, *(float(value) / 100 for value in spec.values())]
    else:
        values = [float(spec)]
    if not values or any(not 0 < value <= 1 for value in values):
        raise ValueError("Expected positive EV2Gym efficiencies no greater than one")
    return values


class FlexParkEnv:
    """Binary offers at session arrival; FlexPark schedules the physical actions.

    Monetary settings are in euros per kWh and can be overridden by keyword or
    a `flexpark` section of the simulation config. `simulator_factory`, when
    supplied, follows the same signature as flexpark.simulator.make_simulator.
    """

    def __init__(self, config_path, *, driver_config_path=None, base_price=None,
                 wear_per_kwh=None, shortfall_penalty=None, simulator_factory=None):
        self.config_path = Path(config_path).resolve()
        with self.config_path.open(encoding="utf-8") as source:
            cfg = (yaml.safe_load(source) or {}).get("flexpark", {})
        if driver_config_path is None:
            driver_config_path = self.config_path.parent / cfg["drivers"] if "drivers" in cfg else (
                Path(__file__).resolve().parents[2] / "configs" / "drivers.yaml")
        self.driver_params = load_driver_params(driver_config_path)
        self.departure_params = load_departure_params(driver_config_path)
        self.flexible = self._flexible_contract(driver_config_path)
        self.default = default_contract()
        self.base_price = float(cfg.get("base_price", 0.40) if base_price is None else base_price)
        self.wear_per_kwh = float(cfg.get("wear_per_kwh", 0.02) if wear_per_kwh is None else wear_per_kwh)
        self.shortfall_penalty = float(cfg.get("shortfall_penalty", 1.0) if shortfall_penalty is None else shortfall_penalty)
        if any(not math.isfinite(x) or x < 0 for x in (self.base_price, self.wear_per_kwh, self.shortfall_penalty)):
            raise ValueError("FlexPark prices, wear and shortfall penalty must be finite and nonnegative")
        self._factory = simulator_factory
        self.sim = None
        self.done = True

    @staticmethod
    def _flexible_contract(driver_config_path):
        with Path(driver_config_path).open(encoding="utf-8") as source:
            contract = yaml.safe_load(source)["contract"]
        return flexible_contract(float(contract["discount"]), float(contract["guarantee"]))

    _observe = observe

    def reset(self, seed=None):
        factory = self._factory
        if factory is None:
            from flexpark.simulator import make_simulator
            factory = make_simulator
        seed = int(seed) if seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        self.sim = factory(str(self.config_path), seed)
        # The bundled EV2Gym constructor calls reset(seed=seed) itself. Its
        # public reset doesn't clear `done`; construct fresh, then reset before
        # any steps (the workplace simulator supports this).
        self.sim.reset(seed=seed)
        self._stations = tuple(self.sim.charging_stations)
        if not self._stations or any(cs.n_ports != 1 or cs.charger_type != "AC" for cs in self._stations):
            raise ValueError("FlexPark requires one-port AC charging stations")
        self.dt = self.sim.timescale / 60.0
        self.horizon = self.sim.simulation_length
        self._driver_rng, self._departure_rng = (np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2))
        self._buy = -np.asarray(self.sim.charge_prices, dtype=float)[[cs.id for cs in self._stations]]
        self._sell = np.asarray(self.sim.discharge_prices, dtype=float)[[cs.id for cs in self._stations]]
        if not (np.isfinite(self._buy).all() and np.isfinite(self._sell).all()):
            raise ValueError("Non-finite simulator price")
        self._sessions = [None] * len(self._stations)
        self._visit_count = 0
        self.done = False
        self._sync_sessions()
        return self._observe()

    def _sync_sessions(self):
        arrivals = []
        for i, cs in enumerate(self._stations):
            ev = cs.evs_connected[0]
            old = self._sessions[i]
            if old is not None and old.ev is ev:
                continue
            if ev is None:
                self._sessions[i] = None
                continue
            if isinstance(ev.charge_efficiency, dict) != isinstance(ev.discharge_efficiency, dict):
                raise ValueError("EV2Gym requires matching charge and discharge efficiency formats")
            _efficiencies(ev.charge_efficiency)
            _efficiencies(ev.discharge_efficiency)
            arrival = float(ev.battery_capacity_at_arrival)
            requested = requested_energy(arrival, min(ev.desired_capacity, ev.battery_capacity))
            deadline = declare_departure(ev.time_of_arrival, ev.time_of_departure, self.sim.timescale,
                                         self.departure_params, self._departure_rng, self.horizon - 1)
            self._visit_count += 1
            self._sessions[i] = _Session(ev, arrival, requested, deadline, self.default,
                                         visit_id=self._visit_count, arrival_step=self.sim.current_step)
            arrivals.append(i)
        return arrivals

    def _resolve_offer(self, session, offered):
        # Draw even when not offered to keep potential responses aligned across policies.
        probability = acceptance_probability(self.flexible, self.base_price, session.requested, self.driver_params)
        accepted = sample_acceptance(probability, self._driver_rng) and offered
        if accepted:
            session.contract = self.flexible
        session.pending = False
        return accepted

    def _port(self, i, session, contract):
        cs, ev = self._stations[i], session.ev
        kw_per_amp = cs.voltage * math.sqrt(min(cs.phases, ev.ev_phases)) / 1000
        station_kw_per_amp = cs.voltage * math.sqrt(cs.phases) / 1000
        target = min(ev.battery_capacity, contract.guaranteed_energy(session.arrival_energy, session.requested))
        if isinstance(ev.charge_efficiency, dict):
            eff = float(np.median(_efficiencies(ev.charge_efficiency)))
        else:
            eff = float(ev.charge_efficiency)
        return Port(
            index=i, transformer=cs.connected_transformer, deadline=session.deadline,
            energy=float(ev.current_capacity), target=target, floor=float(ev.min_battery_capacity),
            can_export=bool(contract.v2g_allowed and self.sim.config["v2g_enabled"]),
            tariff=contract.price(self.base_price), kw_per_amp=kw_per_amp,
            charge_amps=float(cs.max_charge_current), export_amps=abs(cs.max_discharge_current),
            charge_min=max(cs.min_charge_current, ev.min_ac_charge_power / station_kw_per_amp),
            export_min=max(abs(cs.min_discharge_current), abs(ev.min_discharge_power) / station_kw_per_amp),
            charge_limit_kw=float(ev.max_ac_charge_power), export_limit_kw=abs(ev.max_discharge_power),
            charge_eff=eff, export_eff_bound=max(_efficiencies(ev.discharge_efficiency)),
            storage_limit=min(ev.battery_capacity, session.arrival_energy + session.requested),
        )

    def profitable_offers(self):
        """Estimate accepted-contract uplift from current safe export and cheaper service."""
        if self.sim is None:
            raise RuntimeError("Reset FlexPark before requesting offers")
        offers = np.zeros(len(self._sessions), dtype=np.int8)
        if self.done:
            return offers
        t = self.sim.current_step
        limits = [limits_at(tr, t) for tr in self.sim.transformers]
        ports = [self._port(i, s, self.flexible) for i, s in enumerate(self._sessions) if s and s.pending]
        actions = export_actions(ports, limits, self._sell[:, t], self.wear_per_kwh, self.dt)
        for port in ports:
            i = port.index
            s = self._sessions[i]
            default_need = max(0.0, s.guarantee - port.energy)
            flex_need = max(0.0, port.target - port.energy)
            last = max(t, port.deadline)
            cheap = float(np.min(self._buy[i, t:last + 1]))
            amps = -actions[i] * port.export_amps
            spec = s.ev.discharge_efficiency
            eff = spec.get(np.round(amps), 1) / 100 if isinstance(s.ev.charge_efficiency, dict) else spec
            export = min(amps * port.kw_per_amp, port.export_limit_kw) * eff * self.dt
            gain = export * (self._sell[i, t] - port.tariff - self.wear_per_kwh)
            gain += flex_need * (port.tariff - cheap - self.wear_per_kwh)
            gain -= default_need * (self.base_price - cheap - self.wear_per_kwh)
            export_floor = max(port.floor, port.target)
            if port.can_export and last > t and port.storage_limit > export_floor:
                cheap_charge = float(np.min(self._buy[i, t:last]))
                cheap_step = t + int(np.argmin(self._buy[i, t:last]))
                future = online_limits(self.sim.transformers[port.transformer], t, last)[cheap_step - t + 1:]
                room, spread = storage_opportunity(port, future, cheap_charge, self._sell[i, cheap_step + 1:last + 1],
                                                   self.dt, self.wear_per_kwh)
                gain += min(room, port.storage_limit - export_floor) * spread
            offers[i] = gain > TOL
        return offers

    def step(self, offers):
        if self.done:
            raise RuntimeError("Reset FlexPark before stepping")
        offers = np.asarray(offers)
        if offers.shape != (len(self._stations),) or not np.isin(offers, (0, 1)).all():
            raise ValueError("offers must contain one binary value per station")
        t = self.sim.current_step
        sessions = tuple(self._sessions)
        offered_ports, accepted_ports = [], []
        for i, s in enumerate(sessions):
            if s is None or not s.pending:
                continue
            if offers[i]:
                offered_ports.append(i)
            if self._resolve_offer(s, bool(offers[i])):
                accepted_ports.append(i)

        ports = [self._port(i, s, s.contract) for i, s in enumerate(sessions) if s is not None]
        last = max((p.deadline for p in ports), default=t)
        limits = [online_limits(tr, t, last) for tr in self.sim.transformers]
        actions = schedule(ports, limits, self._buy[:, t:], self._sell[:, t:], t, self.dt, self.wear_per_kwh)
        return self._advance(actions, ports, [row[0] for row in limits], offered_ports, accepted_ports)

    def _advance(self, actions, ports, limits, offered_ports, accepted_ports, *, export_floors=None):
        t = self.sim.current_step
        sessions = tuple(self._sessions)
        _, _, terminated, truncated, _ = self.sim.step(actions.copy())

        # EV2Gym settles the old EV before disconnecting it and spawning the
        # next one. current_energy is signed kWh, unlike rounded battery SoC.
        energy = np.array([s.ev.current_energy if s is not None else 0.0 for s in sessions], dtype=float)
        tariffs = [s.contract.price(self.base_price) if s is not None else self.base_price for s in sessions]
        info = settle_energy(energy, tariffs, self._buy[:, t], self._sell[:, t], self.wear_per_kwh)
        savings = energy * (self.base_price - np.asarray(tariffs))
        departures = []
        for i, s in enumerate(sessions):
            if s is None:
                continue
            s.net_energy += energy[i]
            if s.ev is not self._stations[i].evs_connected[0]:
                capacity = float(s.ev.current_capacity)
                departures.append(dict(visit_id=s.visit_id, port=i, arrival_step=s.arrival_step,
                                       departure_step=t, accepted=s.contract.v2g_allowed,
                                       net_delivered_kwh=float(s.net_energy),
                                       customer_savings=float(s.net_energy * (self.base_price - tariffs[i])),
                                       shortfall_kwh=max(0.0, s.guarantee - capacity),
                                       original_shortfall_kwh=max(0.0, s.arrival_energy + s.requested - capacity)))
        shortfall = sum(visit['shortfall_kwh'] for visit in departures)
        original_shortfall = sum(visit['original_shortfall_kwh'] for visit in departures)
        profit = info["driver_revenue"] - info["grid_purchase_cost"] + info["grid_sale_revenue"] - info["wear_cost"]
        penalty = self.shortfall_penalty * shortfall

        power = np.array([tr.current_power for tr in self.sim.transformers], dtype=float)
        amps = np.array([tr.current_amps for tr in self.sim.transformers], dtype=float)
        excess = np.asarray([limit.excess(p, a) for limit, p, a in zip(limits, power, amps)], dtype=float).reshape(-1, 2)
        idle_outside = np.array([limit.idle_outside for limit in limits], dtype=bool)
        excess_idle = np.asarray([limit.excess(limit.base_kw, limit.base_amps) for limit in limits]).reshape(-1, 2)
        port_violations = 0
        gross = np.zeros((len(limits), 2, 2))  # transformer, import/export, kW/A
        for p in ports:
            cs, ev = self._stations[p.index], sessions[p.index].ev
            kwh = energy[p.index]
            floor = max(p.target, p.floor) if export_floors is None else export_floors[p.index]
            realized = np.array([cs.current_power_output, cs.current_total_amps])
            gross[p.transformer, 0] += np.maximum(realized, 0)
            gross[p.transformer, 1] += np.maximum(-realized, 0)
            port_violations += int(
                not all(map(math.isfinite, (kwh, cs.current_power_output, cs.current_total_amps, ev.current_capacity)))
                or abs(cs.current_power_output * self.dt - kwh) > TOL
                or kwh > max(actions[p.index], 0.0) * p.charge_amps * p.kw_per_amp * self.dt + TOL
                or kwh < min(actions[p.index], 0.0) * p.export_amps * p.kw_per_amp * self.dt - TOL
                or cs.current_total_amps > max(actions[p.index], 0.0) * p.charge_amps + TOL
                or cs.current_total_amps < min(actions[p.index], 0.0) * p.export_amps - TOL
                or ev.current_capacity > ev.battery_capacity + 0.01 + TOL  # vendor rounds up to cents
                or (kwh < -TOL and (not p.can_export or ev.current_capacity < floor - TOL))
            )
        gross_budgets = np.asarray([[limit.budget(1), limit.budget(-1)] for limit in limits]).reshape(gross.shape)
        gross_excess = np.maximum(gross - gross_budgets, 0)
        idle_changed = any(idle and (abs(p - limit.base_kw) > TOL or abs(a - limit.base_amps) > TOL)
                           for idle, limit, p, a in zip(idle_outside, limits, power, amps))
        unexpected = bool(port_violations or idle_changed or not (np.isfinite(power).all() and np.isfinite(amps).all())
                          or np.any(excess[~idle_outside] > TOL)
                          or (export_floors is not None and np.any(gross_excess > TOL)))
        self.done = bool(terminated or truncated or unexpected)
        info.update(step=t, offers=len(offered_ports), accepted=len(accepted_ports), departures=len(departures),
                     offered_ports=offered_ports, accepted_ports=accepted_ports,
                     customer_savings=float(savings.sum()), departure_visits=departures,
                     original_shortfall_kwh=float(original_shortfall),
                    shortfall_kwh=float(shortfall), shortfall_penalty=float(penalty), profit=float(profit),
                    overload_kwh=float(excess[:, 0].sum() * self.dt),
                    actions=actions, actual_energy_kwh=energy, transformer_power_kw=power,
                    transformer_current_a=amps, overload_kw=float(excess[:, 0].sum()),
                    overload_a=float(excess[:, 1].sum()), idle_outside_count=int(idle_outside.sum()),
                     idle_outside=idle_outside, idle_overload_kw=float(excess_idle[:, 0].sum()),
                     idle_overload_a=float(excess_idle[:, 1].sum()),
                     transformer_gross=gross, transformer_gross_excess=gross_excess,
                     port_violations=port_violations, safety_violation=unexpected)
        self._sync_sessions()
        obs, mask = self._observe()
        return obs, mask, float(profit - penalty), self.done, info


class DispatchEnv(FlexParkEnv):
    """Continuous one-port AC dispatch with an automatic contract offer per visit.

    The mask denotes occupied ports with usable hardware, not offer eligibility
    or guaranteed headroom. Step info counts arrivals from the action's input
    observation (plus any terminal arrivals) and departures during the step.
    """

    _observe = observe_dispatch

    def _sync_sessions(self):
        self._arrivals = []
        for i in super()._sync_sessions():
            session = self._sessions[i]
            accepted = self._resolve_offer(session, True)
            self._arrivals.append(dict(port=i, visit_id=session.visit_id,
                                       arrival_step=session.arrival_step, accepted=accepted))

    def step(self, actions):
        """Clip finite signed requests to [-1, 1], project, and settle actual energy."""
        if self.done:
            raise RuntimeError("Reset FlexPark before stepping")
        requests = np.asarray(actions, dtype=float)
        if requests.shape != (len(self._stations),) or not np.isfinite(requests).all():
            raise ValueError("actions must contain one finite value per station")
        ports, limits, floors = dispatch_state(self)
        applied = project(self, np.clip(requests, -1, 1), ports, limits, floors)
        arrivals = self._arrivals
        result = self._advance(applied, ports, [row[0] for row in limits], [], [], export_floors=floors)
        if self.done:
            arrivals = arrivals + self._arrivals  # no next action on a terminal arrival
        offered = [visit['port'] for visit in arrivals]
        accepted = [visit['port'] for visit in arrivals if visit['accepted']]
        result[-1].update(requested_actions=requests.copy(), export_floors_kwh=floors,
                          visits=len(arrivals), arrival_visits=arrivals, offers=len(offered),
                          accepted=len(accepted), offered_ports=offered, accepted_ports=accepted)
        return result

    def baseline_actions(self, allow_v2g: bool):
        """Return price-aware requests for step(); the contract policy does not change."""
        if self.sim is None:
            raise RuntimeError("Reset FlexPark before requesting baseline actions")
        if self.done:
            return np.zeros(len(self._stations))
        return baseline_requests(self, allow_v2g)


class ResidualDispatchEnv(DispatchEnv):
    """Zero residual follows the charge-only teacher exactly."""

    def _observe(self):
        obs, mask = observe_dispatch(self)
        if self.done:
            return obs, mask
        _, eligible = residual_requests(self, None, *dispatch_state(self))
        return obs, mask & eligible

    def step_baseline(self, actions):
        return super().step(actions)

    def step(self, actions):
        if self.done:
            raise RuntimeError("Reset FlexPark before stepping")
        proposals = np.asarray(actions, dtype=float)
        if proposals.shape != (len(self._stations),) or not np.isfinite(proposals).all():
            raise ValueError("actions must contain one finite value per station")
        requests, eligible = residual_requests(self, np.clip(proposals, -1, 1), *dispatch_state(self))
        result = super().step(requests)
        result[-1].update(residual_proposals=proposals, export_opportunities=int(eligible.sum()))
        return result
