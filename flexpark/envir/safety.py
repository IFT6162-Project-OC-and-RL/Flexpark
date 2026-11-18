"""One-port AC scheduling against EV2Gym power and current limits."""

from dataclasses import dataclass
import math

import numpy as np


TOL = 1e-6
ACTION_TICKS = 100_000  # EV2Gym rounds normalized actions to five decimals.


@dataclass(frozen=True)
class Port:
    index: int
    transformer: int
    deadline: int
    energy: float
    target: float
    floor: float
    can_export: bool
    tariff: float
    kw_per_amp: float
    charge_amps: float
    export_amps: float
    charge_min: float
    export_min: float
    charge_limit_kw: float
    export_limit_kw: float
    charge_eff: float
    export_eff_bound: float
    storage_limit: float


@dataclass(frozen=True)
class Limits:
    base_kw: float
    base_amps: float
    min_kw: float
    max_kw: float
    min_amps: float
    max_amps: float

    @property
    def idle_outside(self):
        return self.excess(self.base_kw, self.base_amps) != (0.0, 0.0)

    def excess(self, kw, amps):
        return (max(0.0, self.min_kw - kw, kw - self.max_kw),
                max(0.0, self.min_amps - amps, amps - self.max_amps))

    def budget(self, direction):
        if self.idle_outside:
            # An opposite-direction command can be clipped to zero by the EV;
            # do not promise that it will repair an exogenous violation.
            return 0.0, 0.0
        if direction > 0:
            return self.max_kw - self.base_kw, self.max_amps - self.base_amps
        return self.base_kw - self.min_kw, self.base_amps - self.min_amps


def limits_at(transformer, step):
    base = float(transformer.inflexible_load[step] + transformer.solar_power[step])
    return Limits(base, base * 1000 / transformer.voltage,
                  float(transformer.min_power[step]), float(transformer.max_power[step]),
                   float(transformer.min_current[step]), float(transformer.max_current[step]))


def online_limits(transformer, step, last):
    """Persist current net load for planning; use only announced DR limits."""
    current = limits_at(transformer, step)
    nominal_kw = -current.min_kw
    nominal_a = -current.min_amps
    announced = step + getattr(transformer, "steps_ahead", 0)
    return [current, *(
        Limits(current.base_kw, current.base_amps, current.min_kw,
               float(transformer.max_power[h]) if h <= announced else nominal_kw,
               current.min_amps, float(transformer.max_current[h]) if h <= announced else nominal_a)
        for h in range(step + 1, last + 1)
    )]


def _allocate(port, direction, budget, wanted_kw, *, minimum_pulse=True):
    """Quantize down within both budgets; never send a subminimum pilot."""
    if direction > 0:
        pilot, minimum, ev_limit = port.charge_amps, port.charge_min, port.charge_limit_kw
    else:
        pilot, minimum, ev_limit = port.export_amps, port.export_min, port.export_limit_kw
    if pilot <= 0 or wanted_kw <= TOL or ev_limit <= 0:
        return 0.0, 0.0

    # Avoid dropping a tick on exact grid points after converting through kW/A.
    tick_eps = 1e-9
    min_ticks = max(1, math.ceil(minimum / pilot * ACTION_TICKS - tick_eps))
    kw, amps = budget
    safe_amps = min(pilot, amps, kw / port.kw_per_amp)
    safe_ticks = min(ACTION_TICKS, math.floor(safe_amps / pilot * ACTION_TICKS + tick_eps))
    wanted_ticks = math.floor(min(wanted_kw, ev_limit) / port.kw_per_amp / pilot * ACTION_TICKS + tick_eps)
    if direction > 0 and minimum_pulse:
        # A minimum charging pulse may deliver slightly more than the contract
        # target. Never round an export up through its energy floor.
        wanted_ticks = max(min_ticks, wanted_ticks)
    ticks = min(safe_ticks, wanted_ticks)
    if ticks < min_ticks:
        return 0.0, 0.0
    action = ticks / ACTION_TICKS
    return direction * action, action * pilot


def export_actions(ports, limits, sell_prices, wear, dt):
    """Export only stored surplus, without relying on a later recharge."""
    actions = np.zeros(len(sell_prices), dtype=np.float64)
    budgets = [list(limit.budget(-1)) for limit in limits]
    candidates = [p for p in ports if p.can_export]
    for port in sorted(candidates, key=lambda p: -(sell_prices[p.index] - p.tariff - wear)):
        if sell_prices[port.index] <= port.tariff + wear:
            continue
        budget = budgets[port.transformer]
        wanted_kw = max(0.0, port.energy - max(port.floor, port.target)) / dt / port.export_eff_bound
        action, amps = _allocate(port, -1, budget, wanted_kw)
        actions[port.index] = action
        budget[0] -= amps * port.kw_per_amp
        budget[1] -= amps
    return actions


def storage_opportunity(port, limits, buy, future_sell, dt, wear):
    """Estimate profitable future export room for surplus charged at `buy`."""
    if buy > port.tariff - wear:
        return 0.0, 0.0
    room = spread = 0.0
    threshold = max(port.tariff + wear, buy + 2 * wear)
    for limit, sell in zip(limits, future_sell):
        if sell <= threshold:
            continue
        action, amps = _allocate(port, -1, limit.budget(-1), port.export_limit_kw)
        if action:
            room += min(amps * port.kw_per_amp, port.export_limit_kw) * dt * port.export_eff_bound
            spread = max(spread, sell - buy - 2 * wear)
    return room, spread


def schedule(ports, limits, buy_prices, sell_prices, step, dt, wear):
    """Reserve cheap charging slots in earliest-deadline order, then dispatch now.

    Limits are indexed by transformer and horizon offset. Future reservations
    are estimates for currently connected EVs, not hard delivery guarantees.
    Each direction has a separate gross budget, so EV clipping in one direction
    cannot make the other direction unsafe.
    """
    actions = export_actions(ports, [row[0] for row in limits], sell_prices[:, 0], wear, dt)
    budgets = [[list(limit.budget(1)) for limit in row] for row in limits]
    for port in sorted(ports, key=lambda p: (p.deadline, p.index)):
        remaining = max(0.0, port.target - port.energy)
        if remaining <= TOL:
            continue
        slots = budgets[port.transformer]
        last = min(len(slots) - 1, max(0, port.deadline - step))
        # At equal prices, charge early rather than risk a surprise departure.
        order = np.argsort(buy_prices[port.index, :last + 1], kind="stable")
        slots_now = 0.0
        for offset in order:
            budget = slots[offset]
            action, amps = _allocate(port, 1, budget, remaining / dt / port.charge_eff)
            if not action:
                continue
            kw = amps * port.kw_per_amp
            budget[0] -= kw
            budget[1] -= amps
            if offset == 0:
                slots_now = action
            remaining -= min(kw, port.charge_limit_kw) * dt * port.charge_eff
            if remaining <= TOL:
                break
        if slots_now:
            actions[port.index] = slots_now

    for port in ports:
        i = port.index
        export_floor = max(port.floor, port.target)
        if not port.can_export or actions[i] < 0 or port.storage_limit <= export_floor:
            continue
        last = max(0, port.deadline - step)
        row = limits[port.transformer]
        room, _ = storage_opportunity(port, row[1:last + 1], buy_prices[i, 0], sell_prices[i, 1:last + 1], dt, wear)
        if room <= TOL:
            continue
        remaining = min(port.storage_limit, export_floor + room) - port.energy
        budget = budgets[port.transformer][0]
        old_amps = actions[i] * port.charge_amps
        kw_per_amp = port.kw_per_amp
        # Reuse this EV's prior reservation, but only consume the spare budget.
        action, amps = _allocate(port, 1, (budget[0] + old_amps * kw_per_amp, budget[1] + old_amps),
                                 remaining / dt, minimum_pulse=False)
        if action > actions[i]:
            actions[i] = action
            budget[0] -= (amps - old_amps) * kw_per_amp
            budget[1] -= amps - old_amps
    return actions
