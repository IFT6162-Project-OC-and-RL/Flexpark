"""Receding-horizon dispatch with probabilistic departure shortfalls."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import ndtr

from flexpark.envir.drivers import acceptance_probability


@dataclass(frozen=True)
class Session:
    port: int
    ev: object
    station: object
    departure_weights: np.ndarray


def departure_weights(center, spread, remaining):
    """Discrete normal approximation conditioned on the car still being present."""
    if spread == 0:
        weights = np.zeros(remaining)
        weights[int(np.clip(round(center), 0, remaining - 1))] = 1
        return weights
    # The final step also settles vehicles still connected at episode end.
    edges = (np.arange(remaining) - 0.5 - center) / spread
    survival = ndtr(-edges)
    if survival[0] < 1e-12:
        return departure_weights(0, 0, remaining)
    weights = (survival - np.r_[survival[1:], 0]) / survival[0]
    return weights


def _efficiency(profile):
    # EV2Gym accepts a scalar or a table of efficiencies by pilot current.
    return float(np.median(list(profile.values()))) / 100 if isinstance(profile, dict) else float(profile)


class ContractMPC:
    """Optimize only connected cars, then replan after each simulator step."""

    def __init__(self, offers="selective", exact_departures=False, buffer_steps=1):
        if offers not in {"selective", "none", "all"} or buffer_steps < 0:
            raise ValueError("Choose selective, none, or all offers and a nonnegative deadline buffer.")
        self.offers = offers
        self.exact_departures = exact_departures
        self.buffer_steps = buffer_steps
        self.name = f"MPC ({offers} offers, {'exact' if exact_departures else 'declared'} departures)"

    def act(self, env):
        sim = env.ev2gym
        now = sim.current_step
        remaining = env.simulation_length - now
        action = np.zeros(2 * env.n_ports)
        action[:env.n_ports] = -1
        sessions = []
        for port, ev in enumerate(env.port_evs()):
            if ev is None:
                continue
            if self.exact_departures:
                weights = departure_weights(ev.time_of_departure - now, 0, remaining)
            else:
                params = env.departure_params
                center = ev.flex_declared_departure - now - params.bias_minutes / sim.timescale
                weights = departure_weights(center - self.buffer_steps,
                                            params.std_minutes / sim.timescale, remaining)
            sessions.append(Session(port, ev, env.port_station(port), weights))
        if not sessions:
            return action

        # The current dispatch must also work if every pending offer is declined.
        contracts = [s.ev.flex_contract or env.default for s in sessions]
        value, dispatch = self._plan(env, sessions, contracts)
        for index, session in enumerate(sessions):
            ev = session.ev
            if ev.flex_contract is not None or self.offers == "none" or not sim.config["v2g_enabled"]:
                continue
            if self.offers == "all":
                action[session.port] = 1
                continue
            accepted = contracts.copy()
            accepted[index] = env.flexible
            accepted_value, _ = self._plan(env, sessions, accepted)
            probability = acceptance_probability(env.flexible, env.base_price,
                                                 ev.flex_e_req, env.driver_params)
            if probability * (accepted_value - value) > 1e-6:
                action[session.port] = 1
        action[env.n_ports:] = dispatch
        return action

    def _plan(self, env, sessions, contracts):
        sim = env.ev2gym
        now = sim.current_step
        dt = env.dt_hours
        objective, bounds = [], []
        rows, columns, values, limits = [], [], [], []
        balance_rows, balance_columns, balance_values, balances = [], [], [], []
        charge_groups, discharge_groups = {}, {}
        station_charge, station_discharge = {}, {}
        first_actions = []

        def variable(cost, lower=0, upper=None):
            objective.append(cost)
            bounds.append((lower, upper))
            return len(objective) - 1

        def constraint(terms, upper):
            for column, value in terms:
                rows.append(len(limits))
                columns.append(column)
                values.append(value)
            limits.append(upper)

        horizon = 0
        for session, contract in zip(sessions, contracts):
            ev, cs = session.ev, session.station
            # Put the far tail on the last modeled step to keep the LP small.
            last = np.searchsorted(np.cumsum(session.departure_weights), 0.9999)
            weights = session.departure_weights[:last + 1].copy()
            weights[-1] += 1 - weights.sum()
            survival = np.cumsum(weights[::-1])[::-1]
            horizon = max(horizon, len(weights))
            price = contract.price(env.base_price)
            target = contract.guaranteed_energy(ev.battery_capacity_at_arrival, ev.flex_e_req)
            charge_eff = _efficiency(ev.charge_efficiency)
            discharge_eff = _efficiency(ev.discharge_efficiency)
            port_charge = cs.get_max_power() * dt
            port_discharge = abs(cs.get_min_power()) * dt
            max_charge = min(port_charge, ev.max_ac_charge_power * dt) * charge_eff
            max_discharge = min(port_discharge, abs(ev.max_discharge_power) * dt) * discharge_eff
            initial = ev.current_capacity
            floor = min(initial, ev.min_battery_capacity)
            previous_energy = None
            for offset, (risk, present) in enumerate(zip(weights, survival)):
                time = now + offset
                buy_price = -sim.charge_prices[cs.id, time]
                sell_price = sim.discharge_prices[cs.id, time]
                # If a tariff rewards instant cycling, keep this relaxation conservative.
                sell_price = min(sell_price, buy_price + 2 * env.battery_wear - 1e-7)
                charge = variable(present * (buy_price - price + env.battery_wear + 1e-6 * offset),
                                  upper=max_charge)
                # Pending drivers are evaluated as accepted for future steps only.
                can_discharge = (sim.config["v2g_enabled"] and contract.v2g_allowed
                                 and (offset > 0 or ev.flex_contract is not None))
                discharge = variable(present * (price - sell_price + env.battery_wear),
                                     upper=max_discharge if can_discharge else 0)
                energy = variable(0, floor, ev.battery_capacity)
                balance = [(energy, 1), (charge, -1), (discharge, 1)]
                if previous_energy is not None:
                    balance.append((previous_energy, -1))
                rhs = initial if previous_energy is None else 0
                for column, value in balance:
                    balance_rows.append(len(balances))
                    balance_columns.append(column)
                    balance_values.append(value)
                balances.append(rhs)
                previous_energy = energy
                if risk > 0:
                    shortfall = variable(risk * env.penalty)
                    constraint([(energy, -1), (shortfall, -1)], -target)
                group = (cs.connected_transformer, offset)
                charge_groups.setdefault(group, []).append((charge, 1))
                discharge_groups.setdefault(group, []).append((discharge, 1))
                if cs.n_ports > 1:
                    station_charge.setdefault((cs.id, offset), []).append((charge, 1 / charge_eff))
                    station_discharge.setdefault((cs.id, offset), []).append((discharge, 1 / discharge_eff))
                if offset == 0:
                    first_actions.append((session.port, charge, discharge,
                                          port_charge * charge_eff, port_discharge * discharge_eff))

        for tr in sim.transformers:
            load, pv = tr.get_load_pv_forecast(now, horizon)
            upper = tr.get_power_limits(now, horizon) - load - pv
            upper[0] = tr.max_power[now] - load[0] - pv[0]
            lower = tr.min_power[now:now + horizon] - load - pv
            for offset in range(horizon):
                group = (tr.id, offset)
                if group in charge_groups:
                    constraint(charge_groups[group], max(0, upper[offset]) * dt)
                    constraint(discharge_groups[group], max(0, -lower[offset]) * dt)
        for (station, offset), terms in station_charge.items():
            cs = sim.charging_stations[station]
            constraint(terms, cs.get_max_power() * dt)
            constraint(station_discharge[station, offset], abs(cs.get_min_power()) * dt)

        matrix = coo_matrix((values, (rows, columns)), shape=(len(limits), len(objective))).tocsc()
        equalities = coo_matrix((balance_values, (balance_rows, balance_columns)),
                               shape=(len(balances), len(objective))).tocsc()
        problem = dict(A_ub=matrix, b_ub=limits, A_eq=equalities, b_eq=balances, bounds=bounds)
        result = linprog(objective, **problem, method="highs")
        if not result.success:
            result = linprog(objective, **problem, method="highs-ipm", options={"presolve": False})
        if not result.success:
            raise RuntimeError(f"MPC could not solve dispatch at step {now}: {result.message}")
        dispatch = np.zeros(env.n_ports)
        for port, charge, discharge, charge_scale, discharge_scale in first_actions:
            if charge_scale > 0:
                dispatch[port] += result.x[charge] / charge_scale
            if discharge_scale > 0:
                dispatch[port] -= result.x[discharge] / discharge_scale
        return -result.fun, dispatch
