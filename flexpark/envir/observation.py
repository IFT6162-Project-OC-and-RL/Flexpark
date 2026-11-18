"""Fixed-width station features and an independent one-shot offer mask."""

import numpy as np

from .safety import limits_at


def observe(env):
    """Flatten progress, then eleven features per station in action order.

    Station order: occupied, SoC, requested kWh, outstanding guaranteed kWh,
    declared time left (fraction of horizon), offer eligibility, active V2G
    contract, buy price, sell price, and transformer import/export headroom.
    """
    step = env.sim.current_step
    tokens = np.zeros((len(env._sessions), 11), dtype=np.float32)
    mask = np.zeros(len(tokens), dtype=bool)
    if not env.done:
        tokens[:, 7] = env._buy[:, step]
        tokens[:, 8] = env._sell[:, step]
        limits = [limits_at(tr, step) for tr in env.sim.transformers]
        for i, cs in enumerate(env._stations):
            limit = limits[cs.connected_transformer]
            tokens[i, 9:] = (limit.budget(1)[0] / 100.0, limit.budget(-1)[0] / 100.0)
        for i, session in enumerate(env._sessions):
            if session is None:
                continue
            ev = session.ev
            mask[i] = session.pending
            tokens[i, :7] = (
                1.0, ev.current_capacity / ev.battery_capacity, session.requested,
                max(0.0, session.guarantee - ev.current_capacity),
                max(0, session.deadline - step + 1) / env.horizon,
                session.pending, session.contract.v2g_allowed,
            )
    return np.concatenate((np.array([step / env.horizon], dtype=np.float32), tokens.ravel())), mask
