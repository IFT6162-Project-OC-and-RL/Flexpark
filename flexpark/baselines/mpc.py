"""Receding-horizon baseline for the FlexPark offer-and-power action."""

from collections import defaultdict
from math import ceil, sqrt

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from flexpark.baselines.contract_mpc import ContractMPC as ContractMPC, departure_weights as departure_weights
from flexpark.envir.drivers import acceptance_probability
from flexpark.envir.safety import _MARGIN


class MPC:
    """Plan through connected EVs' predicted departures using day-ahead prices."""

    name = "MPC"

    def act(self, env) -> np.ndarray:
        """Return [contract offers | normalized charger commands] for this step."""
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        ports = [
            (i, ev, env.port_station(i))
            for i, ev in enumerate(env.port_evs())
            if ev is not None
        ]
        sim = env.ev2gym
        t = sim.current_step
        if not ports or t >= sim.simulation_length:
            return action

        # EV2Gym serves the EV on its departure step before unplugging it.
        # A vehicle still connected after its declared departure gets one step.
        stays = [
            min(sim.simulation_length - t, max(1, departure - t + 1))
            for departure in (
                ev.time_of_departure if env.reveal_true_departure else ev.flex_declared_departure
                for _, ev, _ in ports
            )
        ]
        horizon = max(stays)
        headroom = []
        for tr in sim.transformers:
            # Use measured load/PV now and EV2Gym's forecasts in future steps.
            future = slice(t + 1, t + horizon)
            fixed_power = np.r_[
                tr.inflexible_load[t] + tr.solar_power[t],
                tr.inflexible_load_forecast[future] + tr.pv_generation_forecast[future],
            ]
            upper = tr.get_power_limits(t, horizon)
            upper[0] = tr.max_power[t]
            lower = tr.min_power[t:t + horizon]
            # Match the directional headroom and margin in FlexPark's safety layer.
            headroom.append((
                np.maximum(upper - fixed_power, 0) * (1 - _MARGIN),
                np.maximum(fixed_power - lower, 0) * (1 - _MARGIN),
            ))

        # Pending drivers can reject an offer before this command is executed.
        # Plan joint dispatch under c0 for pending drivers and honor confirmed
        # contracts for everyone else. Apply just the first command per EV.
        sessions = [
            (ev, station, stay, ev.flex_contract or env.default)
            for (_, ev, station), stay in zip(ports, stays)
        ]
        _, commands = _dispatch(env, sessions, headroom)
        for (port, _, _), session, command in zip(ports, sessions, commands):
            ev, station, stay, _ = session
            action[env.n_ports + port] = command
            if ev.flex_contract is not None:
                continue
            probability = acceptance_probability(
                env.flexible, env.base_price, ev.flex_e_req, env.driver_params
            )
            if probability == 0:
                continue

            # Eq. (26) estimates the value of an offer from two single-EV
            # plans under the same prices, headroom and safe first command.
            # The rejection branch is c0, so it cancels from the expected gain.
            default_profit, _ = _dispatch(env, [session], headroom, first_command=command)
            flexible_profit, _ = _dispatch(
                env, [(ev, station, stay, env.flexible)], headroom, first_command=command
            )
            discount = env.flexible.discount * env.base_price * ev.flex_e_req
            if flexible_profit - default_profit > discount + 1e-8:
                action[port] = 1
        return action


def _efficiency(value, rated_current):
    """Use a constant efficiency at the rated command for EV2Gym lookup tables."""
    return value.get(round(rated_current), 1) / 100 if isinstance(value, dict) else value


def _dispatch(env, sessions, headroom, first_command=None):
    """Return predicted profit and the first normalized command for each EV."""
    sim = env.ev2gym
    t = sim.current_step
    cost, lower, upper, integrality = [], [], [], []
    rows, cols, coefficients, row_lower, row_upper = [], [], [], [], []
    station_power = defaultdict(lambda: ([], []))
    transformer_power = defaultdict(lambda: ([], []))
    first_powers = []

    def variable(lo, hi, objective=0.0, binary=False):
        index = len(cost)
        lower.append(lo)
        upper.append(hi)
        cost.append(objective)
        integrality.append(int(binary))
        return index

    def constraint(indices, values, lo=-np.inf, hi=np.inf):
        rows.extend([len(row_lower)] * len(indices))
        cols.extend(indices)
        coefficients.extend(values)
        row_lower.append(lo)
        row_upper.append(hi)

    for ev, station, stay, contract in sessions:
        station_charge = station.get_max_power()
        station_discharge = abs(station.get_min_power())
        max_charge = min(station_charge, ev.max_ac_charge_power)
        max_discharge = min(station_discharge, abs(ev.max_discharge_power))
        if not contract.v2g_allowed or ev.current_capacity < ev.min_battery_capacity:
            max_discharge = 0
        # EV2Gym rounds normalized commands to five decimals. Round minimum
        # active powers up to a command the charger can actually deliver.
        min_charge = max(station.get_min_charge_power(), ev.min_ac_charge_power)
        min_discharge = max(
            station_discharge * abs(station.min_discharge_current / station.max_discharge_current)
            if station_discharge else 0,
            abs(ev.min_discharge_power),
        )
        if station_charge and min_charge:
            min_charge = ceil(1e5 * min_charge / station_charge) * station_charge / 1e5
        if station_discharge and min_discharge:
            min_discharge = ceil(1e5 * min_discharge / station_discharge) * station_discharge / 1e5
        if min_charge > max_charge:
            max_charge = 0
        if min_discharge > max_discharge:
            max_discharge = 0

        phase_ratio = sqrt(min(ev.ev_phases, station.phases) / station.phases)
        # Convert nominal charger kW to battery kWh per step as in (10)-(16).
        # The linear prediction approximates EV2Gym's taper and SoC rounding.
        charge_gain = env.dt_hours * phase_ratio * _efficiency(
            ev.charge_efficiency, max_charge * abs(station.max_charge_current) / station_charge
            if station_charge else 0,
        )
        discharge_loss = env.dt_hours * phase_ratio * _efficiency(
            ev.discharge_efficiency,
            max_discharge * abs(station.max_discharge_current) / station_discharge
            if station_discharge else 0,
        )
        driver_price = contract.price(env.base_price)
        guaranteed = contract.guaranteed_energy(ev.battery_capacity_at_arrival, ev.flex_e_req)
        # If the arrival is already below the operating minimum, allow
        # charging from that measured state and keep discharge disabled.
        min_energy = min(ev.min_battery_capacity, ev.current_capacity)
        max_energy = max(ev.battery_capacity, ev.current_capacity)
        previous_energy = variable(ev.current_capacity, ev.current_capacity)

        for k in range(stay):
            charge_cap, discharge_cap = max_charge, max_discharge
            charge_floor = discharge_floor = 0.0
            if k == 0 and first_command is not None:
                charge_floor = charge_cap = max(first_command, 0) * station_charge
                discharge_floor = discharge_cap = max(-first_command, 0) * station_discharge

            # Minimize -J. Charge and discharge are both nonnegative magnitudes.
            # EV2Gym's buying price is signed, and the reward settles both grid
            # and driver payments on exchanged battery kWh.
            charge_cost = env.battery_wear - driver_price - sim.charge_prices[station.id, t + k]
            discharge_cost = env.battery_wear + driver_price - sim.discharge_prices[station.id, t + k]
            charge = variable(charge_floor, charge_cap, charge_cost * charge_gain)
            discharge = variable(discharge_floor, discharge_cap, discharge_cost * discharge_loss)
            energy = variable(min_energy, max_energy)
            constraint(
                [energy, previous_energy, charge, discharge],
                [1, -1, -charge_gain, discharge_loss], lo=0, hi=0,
            )
            previous_energy = energy

            # Enforce mode exclusivity explicitly when cycling within a step
            # could pay, or when a direction has a nonzero minimum power.
            # Otherwise removing equal battery kWh in both directions strictly
            # improves profit and frees headroom, so the LP already separates them.
            modes = []
            needs_both_modes = charge_cap > 0 and discharge_cap > 0 and (
                min_charge > 0 or min_discharge > 0 or charge_cost + discharge_cost <= 0
            )
            for power, minimum, maximum in (
                (charge, min_charge, charge_cap), (discharge, min_discharge, discharge_cap)
            ):
                if maximum > 0 and (minimum > 0 or needs_both_modes):
                    mode = variable(0, 1, binary=True)
                    constraint([power, mode], [1, -maximum], hi=0)
                    if minimum > 0:
                        constraint([power, mode], [1, -minimum], lo=0)
                    modes.append(mode)
            if len(modes) == 2:
                constraint(modes, [1, 1], hi=1)

            station_ch, station_dis = station_power[station.id, k]
            station_ch.append(charge)
            station_dis.append(discharge)
            transformer_ch, transformer_dis = transformer_power[station.connected_transformer, k]
            transformer_ch.append(charge)
            transformer_dis.append(discharge)
            if k == 0:
                first_powers.append((charge, discharge, station_charge, station_discharge))

        # Eq. (23)-(24). E_departure + s >= E*, with s priced at lambda per kWh.
        shortfall = variable(0, np.inf, env.penalty)
        constraint([energy, shortfall], [1, 1], lo=guaranteed)

    # Directional budgets also work when multiple ports share a station.
    # The transformer limits include the load, PV and known demand response.
    stations = {station.id: station for _, station, _, _ in sessions}
    for (station_id, _), (charging, discharging) in station_power.items():
        station = stations[station_id]
        # Leave room for per-port rounding when multiple EVs share a charger.
        margin = 1 - _MARGIN if len(charging) > 1 else 1
        constraint(charging, [1] * len(charging), hi=margin * station.get_max_power())
        constraint(discharging, [1] * len(discharging), hi=margin * abs(station.get_min_power()))
    for (transformer, k), (charging, discharging) in transformer_power.items():
        charge_limit, discharge_limit = headroom[transformer]
        constraint(charging, [1] * len(charging), hi=charge_limit[k])
        constraint(discharging, [1] * len(discharging), hi=discharge_limit[k])

    matrix = coo_matrix((coefficients, (rows, cols)), shape=(len(row_lower), len(cost))).tocsc()
    result = milp(
        cost,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, row_lower, row_upper),
    )
    if not result.success:
        raise RuntimeError(f"MPC optimization failed at step {t}: {result.message}")

    commands = []
    for charge, discharge, station_charge, station_discharge in first_powers:
        charge_fraction = result.x[charge] / station_charge if station_charge else 0.0
        discharge_fraction = result.x[discharge] / station_discharge if station_discharge else 0.0
        commands.append(float(np.clip(charge_fraction - discharge_fraction, -1, 1)))
    return -result.fun, commands
