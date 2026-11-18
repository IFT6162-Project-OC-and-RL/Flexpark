"""Online state, safety projection and reference policies for continuous dispatch."""

from dataclasses import replace
import math

import numpy as np

from .safety import _allocate, online_limits, schedule


PORT_FEATURES = (
    'occupied', 'accepted', 'can_export', 'transformer', 'energy_kwh', 'battery_kwh',
    'arrival_kwh', 'requested_kwh', 'target_kwh', 'declared_slots', 'battery_floor_kwh',
    'export_floor_kwh', 'tariff', 'buy_price', 'sell_price', 'future_min_buy', 'future_max_sell',
    'import_kw', 'import_a', 'export_kw', 'export_a', 'kw_per_amp',
    'charge_amps', 'export_amps', 'charge_min_amps', 'export_min_amps',
    'charge_limit_kw', 'export_limit_kw', 'charge_eff_estimate', 'charge_eff_max', 'export_eff_max',
)


def _charge_efficiency(ev, amps=None):
    spec = ev.charge_efficiency
    if not isinstance(spec, dict):
        return float(spec)
    if amps is None:
        return max([0.01, *(float(value) / 100 for value in spec.values())])
    return float(spec.get(np.round(amps), 1)) / 100


def dispatch_state(env):
    t = env.sim.current_step
    ports = [env._port(i, s, s.contract) for i, s in enumerate(env._sessions) if s is not None]
    last = max(t, max((p.deadline for p in ports), default=t))
    limits = [online_limits(tr, t, last) for tr in env.sim.transformers]
    floors = np.zeros(len(env._stations))
    # Give every connected EV an exclusive share in each remaining slot, even if
    # it already meets its target. Two exporters cannot claim the same recharge.
    contenders = np.zeros((len(limits), last - t + 1), dtype=int)
    for p in ports:
        contenders[p.transformer, 1:max(0, p.deadline - t) + 1] += 1
    for p in ports:
        reserve = 0.0
        if p.can_export:
            ev = env._sessions[p.index].ev
            row = limits[p.transformer]
            for offset in range(1, p.deadline - t + 1):
                count = contenders[p.transformer, offset]
                budget = tuple(min(now, future) / count
                               for now, future in zip(row[0].budget(1), row[offset].budget(1)))
                _, amps = _allocate(p, 1, budget, p.charge_limit_kw, minimum_pulse=False)
                gain = amps * p.kw_per_amp * env.dt * _charge_efficiency(ev, amps)
                transition = float(getattr(ev, 'transition_soc', 1.0))
                if transition < 1.0:
                    # Estimate at the target SoC, not at the lower post-export SoC.
                    taper_span = ev.battery_capacity * (1 - transition)
                    room = min(taper_span, max(0.0, ev.battery_capacity - p.target))
                    rate = min(1.0, float(getattr(ev, 'transition_soc_multiplier', 1.0)))
                    gain = min(gain, room * -math.expm1(-rate * gain / taper_span))
                reserve += 0.8 * gain  # leave margin for forecast and model error
        floors[p.index] = max(p.floor, p.target - reserve)
    return ports, limits, floors


def project(env, requests, ports, limits, floors):
    actions = np.zeros(len(env._stations))
    budgets = {direction: [list(row[0].budget(direction)) for row in limits] for direction in (1, -1)}
    # Earliest declared deadline gets first use of a congested transformer.
    for p in sorted(ports, key=lambda port: (port.deadline, port.index)):
        i = p.index
        if requests[i] > 0:
            direction = 1
            ev = env._sessions[i].ev
            # The vendor rounds stored energy up to cents after dispatch.
            cap = math.floor(ev.battery_capacity * 100 + 1e-9) / 100
            wanted = min(requests[i] * p.charge_amps * p.kw_per_amp,
                         (cap - p.energy) / (env.dt * _charge_efficiency(ev)))
        elif requests[i] < 0 and p.can_export:
            direction = -1
            wanted = min(-requests[i] * p.export_amps * p.kw_per_amp,
                         (p.energy - floors[i]) / (env.dt * p.export_eff_bound))
        else:
            continue
        budget = budgets[direction][p.transformer]
        actions[i], amps = _allocate(p, direction, budget, wanted, minimum_pulse=False)
        budget[0] -= amps * p.kw_per_amp
        budget[1] -= amps
    return actions


def baseline_requests(env, allow_v2g):
    t = env.sim.current_step
    ports, limits, floors = dispatch_state(env)
    actions = schedule([replace(p, can_export=False) for p in ports], limits,
                       env._buy[:, t:], env._sell[:, t:], t, env.dt, env.wear_per_kwh)
    if allow_v2g:
        for p in ports:
            i = p.index
            if not p.can_export or p.export_amps <= 0 or actions[i] > 0 or p.energy <= floors[i]:
                continue
            threshold = p.tariff + env.wear_per_kwh
            if p.energy > max(p.floor, p.target) and env._sell[i, t] > threshold:
                # Stored surplus need not be bought back unless the spread warrants it.
                stored_surplus = p.energy - max(p.floor, p.target)
                max_export = env.dt * p.export_eff_bound * p.kw_per_amp * p.export_amps
                actions[i] = -min(1.0, stored_surplus / max_export)
            if p.deadline > t:
                replacement = np.min(env._buy[i, t + 1:p.deadline + 1]) + 2 * env.wear_per_kwh
                if env._sell[i, t] > max(threshold, replacement):
                    actions[i] = -1.0
    return actions


def residual_requests(env, proposals, ports, limits, floors):
    """Preserve teacher charging and expose bounded export opportunities only."""
    t = env.sim.current_step
    actions = schedule([replace(p, can_export=False) for p in ports], limits,
                       env._buy[:, t:], env._sell[:, t:], t, env.dt, env.wear_per_kwh)
    eligible = np.zeros(len(actions), dtype=bool)
    for p in ports:
        i = p.index
        if not p.can_export or actions[i] > 0 or p.energy <= floors[i] or p.export_amps <= 0:
            continue
        sell = env._sell[i, t]
        replacement = 0.0
        # One hour of departure buffer, one future slot of recoverable energy.
        for h in range(t + 1, p.deadline - 3):
            if sell - env._buy[i, h] <= 2 * env.wear_per_kwh + 0.02:
                continue
            count = sum(q.transformer == p.transformer and q.deadline >= h for q in ports)
            budget = tuple(min(a, b) / count for a, b in zip(limits[p.transformer][0].budget(1),
                                                           limits[p.transformer][h-t].budget(1)))
            _, amps = _allocate(p, 1, budget, p.charge_limit_kw, minimum_pulse=False)
            replacement = max(replacement, 0.5 * amps * p.kw_per_amp * env.dt * p.charge_eff)
        surplus = max(0.0, p.energy - max(p.target, p.floor))
        if sell <= p.tariff + env.wear_per_kwh:
            surplus = 0.0
        export = min(max(0.0, p.energy - floors[i]), max(surplus, p.energy - p.target + replacement) if replacement else surplus)
        kw = export / (env.dt * p.export_eff_bound)
        cap, _ = _allocate(p, -1, limits[p.transformer][0].budget(-1), kw)
        eligible[i] = cap < 0
        if proposals is not None and eligible[i]:
            actions[i] = cap * max(0.0, -proposals[i])
    return actions, eligible


def observe_dispatch(env):
    """Progress and slot hours, followed by PORT_FEATURES in station order."""
    t = env.sim.current_step
    tokens = np.zeros((len(env._stations), len(PORT_FEATURES)), dtype=np.float32)
    mask = np.zeros(len(tokens), dtype=bool)
    if not env.done:
        ports, limits, floors = dispatch_state(env)
        for p in ports:
            i = p.index
            s = env._sessions[i]
            limit = limits[p.transformer][0]
            last = max(t, p.deadline)
            start = min(t + 1, last)
            unbounded = (math.inf, math.inf)
            mask[i] = bool(_allocate(p, 1, unbounded, p.charge_limit_kw, minimum_pulse=False)[0]
                           or (p.can_export and _allocate(p, -1, unbounded, p.export_limit_kw)[0]))
            tokens[i] = (
                1, s.contract.v2g_allowed, p.can_export, p.transformer, p.energy, s.ev.battery_capacity,
                s.arrival_energy, s.requested, p.target, last - t + 1, p.floor, floors[i],
                p.tariff, env._buy[i, t], env._sell[i, t],
                np.min(env._buy[i, start:last + 1]), np.max(env._sell[i, start:last + 1]),
                *limit.budget(1), *limit.budget(-1), p.kw_per_amp,
                p.charge_amps, p.export_amps, p.charge_min, p.export_min,
                p.charge_limit_kw, p.export_limit_kw, p.charge_eff, _charge_efficiency(s.ev), p.export_eff_bound,
            )
    return np.concatenate((np.array([t / env.horizon, env.dt], dtype=np.float32), tokens.ravel())), mask
