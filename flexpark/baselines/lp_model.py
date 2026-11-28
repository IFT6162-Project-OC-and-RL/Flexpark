"""Programme linéaire de recharge, commun au MPC et à l'oracle.

Le problème (sur un horizon de K pas, k = 0..K−1, durée Δt en heures)
--------------------------------------------------------------------
Variables, pour chaque VE i et chaque pas k où il est branché :
    c_ik ≥ 0   puissance de charge (kW)
    d_ik ≥ 0   puissance de décharge V2G (kW), forcée à 0 sans contrat flexible
    s_i  ≥ 0   énergie garantie manquante (kWh), variable d'écart

c et d sont les puissances CÔTÉ BATTERIE (le rendement est déjà inclus dans
leurs bornes : Pch = η × puissance max). Énergie :
    E_ik = E_i0 + Δt · Σ_{j < k} (c_ij − d_ij)        (au début du pas k)

Maximiser le profit de l'opérateur (même J que l'environnement) :
    Σ_i Σ_k Δt [ π_i (c_ik − d_ik)          paiement du conducteur (a)
               − p_k c_ik + q_k d_ik        achat (b) et revente (c) au réseau
               − κ (c_ik + d_ik) ]          usure (d)
    − λ Σ_i s_i                             garantie non tenue (e)

sous les contraintes
    0 ≤ c_ik ≤ Pch_i,   0 ≤ d_ik ≤ Pdis_i                  (bornes du VE et de la borne)
    Emin_i ≤ E_ik ≤ Cap_i                                    (batterie)
    Δt c_ik ≤ (1 − ρ_i)(Cap_i − E_ik)                        (ralentissement près de 100 %, modèle d'EV2Gym)
    E_i,target(i) + s_i ≥ E*_i                               (garantie, si le départ est dans l'horizon)
    Σ_i c_ik ≤ Haut_k,   Σ_i d_ik ≤ −Bas_k                  (transformateur, par transformateur)

Sans V2G, le modèle est un PL. Dès qu'un VE peut décharger, des variables
binaires interdisent de charger et décharger au même pas (MILP HiGHS).
Les contraintes ordinaires de transformateur portent sur la puissance pilote
c/eta_ch et d/eta_dis, comme la projection de sécurité. La dynamique batterie
et le comptage réseau restent ceux, approximatifs, d'EV2Gym.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


@dataclass
class EVPlanInput:
    """Ce que l'optimiseur sait d'un VE."""
    key: object          # identifiant libre (pour retrouver le plan du VE)
    start: int           # premier pas (dans l'horizon) où il est branché
    end: int             # dernier pas (inclus) où il peut charger
    e0: float            # énergie au début de `start` (kWh)
    e_min: float
    cap: float
    p_ch: float          # puissance de charge max (kW)
    p_dis: float         # puissance de décharge max (kW) ; 0 sans contrat flexible
    e_target: float      # garantie E* (kWh)
    target: int | None   # pas (dans l'horizon) où E* doit être atteinte ; None = pas de garantie dans l'horizon
    price_driver: float  # π(1 − δv) : ce que paie le conducteur par kWh
    transformer: int = 0
    eta_ch: float = 1.0
    eta_dis: float = 1.0
    station: int | None = None
    station_ch: float = float("inf")
    station_dis: float = float("inf")
    taper: float = 0.0   # ρ ∈ [0, 1) : au-dessus du seuil, l'écart à 100 % est multiplié par ρ à chaque pas


def solve_charging_lp(evs: list[EVPlanInput], p_buy: np.ndarray, p_sell: np.ndarray,
                      upper: np.ndarray, lower: np.ndarray, dt: float,
                      wear: float, penalty: float) -> tuple[dict, float]:
    """Résout le programme linéaire.

    p_buy, p_sell : prix réseau d'achat et de vente signés (€/kWh), taille K.
    upper, lower  : tableaux (n_transformateurs, K) : puissance max / min laissée aux VE (kW).
    Renvoie ({key: puissance nette (kW) par pas de l'horizon}, profit optimal du modèle en €).
    """
    p_buy, p_sell = np.asarray(p_buy, dtype=float), np.asarray(p_sell, dtype=float)
    upper, lower = np.asarray(upper, dtype=float), np.asarray(lower, dtype=float)
    K = len(p_buy)
    if K == 0 or p_buy.ndim != 1 or p_sell.shape != p_buy.shape:
        raise ValueError("Prices must be nonempty vectors of equal length")
    if upper.ndim != 2 or upper.shape[1] != K or lower.shape != upper.shape:
        raise ValueError("Transformer limits must have shape (n_transformers, K)")
    if not all(np.all(np.isfinite(x)) for x in (p_buy, p_sell, upper, lower)):
        raise ValueError("Prices and transformer limits must be finite")
    if np.any(lower > upper) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid power interval or timestep")
    if any(not np.isfinite(x) or x < 0 for x in (wear, penalty)):
        raise ValueError("wear and penalty must be finite and nonnegative")
    if len({ev.key for ev in evs}) != len(evs):
        raise ValueError("EV keys must be unique")
    for ev in evs:
        if not 0 <= ev.start <= ev.end < K or not 0 <= ev.transformer < len(upper):
            raise ValueError("EV interval or transformer outside planning horizon")
        if not (0 < ev.eta_ch <= 1 and 0 < ev.eta_dis <= 1 and 0 <= ev.taper < 1):
            raise ValueError("Invalid efficiency or taper")
        if ev.p_ch < 0 or ev.p_dis < 0 or ev.cap < ev.e_min:
            raise ValueError("Invalid EV power/capacity bounds")
        if ev.target is not None and not ev.start <= ev.target <= ev.end:
            raise ValueError("Target outside EV interval")
    if not evs:
        if np.any(upper < 0) or np.any(lower > 0):
            raise RuntimeError("No EV available to compensate fixed transformer load")
        return {}, 0.0

    # --- indexation des variables : [c_i(start..end), d_i(start..end)] pour chaque VE, puis s_i ---
    blocks, n = [], 0
    for ev in evs:
        L = ev.end - ev.start + 1
        blocks.append((n, n + L, L))          # c commence à n, d commence à n + L
        n += 2 * L
    s_index = {i: n + i for i in range(len(evs))}
    n_var = n + len(evs)
    mode_index = {}
    for i, ev in enumerate(evs):
        if ev.p_dis > 0:
            mode_index[i] = n_var
            n_var += ev.end - ev.start + 1
    integrality = np.zeros(n_var, dtype=int)

    cost = np.zeros(n_var)
    lb = np.zeros(n_var)
    ub = np.zeros(n_var)
    rows, cols, vals, b_ub = [], [], [], []
    r = 0

    def add(row_entries, rhs):
        nonlocal r
        for c, v in row_entries:
            rows.append(r); cols.append(c); vals.append(v)
        b_ub.append(rhs)
        r += 1

    for i, (ev, (c0, d0, L)) in enumerate(zip(evs, blocks)):
        ks = np.arange(ev.start, ev.end + 1)
        # coût = − profit (linprog minimise)
        cost[c0:c0 + L] = -dt * (ev.price_driver - p_buy[ks] - wear)
        cost[d0:d0 + L] = -dt * (-ev.price_driver + p_sell[ks] - wear)
        ub[c0:c0 + L] = ev.p_ch
        ub[d0:d0 + L] = ev.p_dis
        cost[s_index[i]] = penalty
        ub[s_index[i]] = np.inf
        if i in mode_index:
            z0 = mode_index[i]
            ub[z0:z0 + L] = 1
            integrality[z0:z0 + L] = 1
            for m in range(L):
                add([(c0 + m, 1), (z0 + m, -ev.p_ch)], 0)
                add([(d0 + m, 1), (z0 + m, ev.p_dis)], ev.p_dis)

        # batterie : Emin ≤ e0 + dt Σ_{j≤k}(c − d) ≤ cap, pour chaque k
        for m in range(L):
            cum = [(c0 + j, dt) for j in range(m + 1)] + [(d0 + j, -dt) for j in range(m + 1)]
            add(cum, ev.cap - ev.e0)                                    # haut
            add([(c, -v) for c, v in cum], ev.e0 - ev.e_min)            # bas

        # ralentissement près de 100 % (EV2Gym) : dt c_m ≤ (1 − ρ)(cap − E_m), E_m = e0 + dt Σ_{j<m}(c − d)
        if ev.taper > 0:
            g = 1.0 - ev.taper
            for m in range(L):
                row = [(c0 + m, dt)] + [(c0 + j, g * dt) for j in range(m)] + [(d0 + j, -g * dt) for j in range(m)]
                add(row, g * (ev.cap - ev.e0))

        # garantie : e0 + dt Σ_{j≤target}(c − d) + s ≥ E*   ⇔   −dt Σ(c − d) − s ≤ e0 − E*
        if ev.target is not None:
            m = int(np.clip(ev.target - ev.start, 0, L - 1))
            cum = [(c0 + j, -dt) for j in range(m + 1)] + [(d0 + j, dt) for j in range(m + 1)]
            add(cum + [(s_index[i], -1.0)], ev.e0 - ev.e_target)

    # Ordinary limits match the conservative pilot-power safety layer.
    # If fixed loads alone exceed a limit, require actual battery-side compensation.
    for w in range(upper.shape[0]):
        for k in range(K):
            ch, dis, net = [], [], []
            for ev, (c0, d0, L) in zip(evs, blocks):
                if ev.transformer == w and ev.start <= k <= ev.end:
                    ci, di = c0 + k - ev.start, d0 + k - ev.start
                    ch.append((ci, 1 / ev.eta_ch))
                    dis.append((di, 1 / ev.eta_dis))
                    net.extend([(ci, 1), (di, -1)])
            if lower[w, k] <= 0 <= upper[w, k]:
                add(ch, float(upper[w, k]))
                add(dis, -float(lower[w, k]))
            else:
                add(net, float(upper[w, k]))
                add([(j, -v) for j, v in net], -float(lower[w, k]))

    # Shared station budget: also prevents EV2Gym's multiport renormalization.
    stations = {ev.station for ev in evs if ev.station is not None}
    for station in stations:
        members = [(ev, block) for ev, block in zip(evs, blocks) if ev.station == station]
        ch_limit = min(ev.station_ch for ev, _ in members)
        dis_limit = min(ev.station_dis for ev, _ in members)
        for k in range(K):
            ch, dis = [], []
            for ev, (c0, d0, L) in members:
                if ev.start <= k <= ev.end:
                    ch.append((c0 + k - ev.start, 1 / ev.eta_ch))
                    dis.append((d0 + k - ev.start, 1 / ev.eta_dis))
            if np.isfinite(ch_limit):
                add(ch, ch_limit)
            if np.isfinite(dis_limit):
                add(dis, dis_limit)

    A = coo_matrix((vals, (rows, cols)), shape=(r, n_var)).tocsc()
    if mode_index:
        res = milp(cost, integrality=integrality, bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(A, -np.inf, np.array(b_ub)),
                   options={"time_limit": 10.0, "mip_rel_gap": 1e-6})
    else:
        res = linprog(cost, A_ub=A, b_ub=np.array(b_ub),
                      bounds=list(zip(lb, ub)), method="highs")
    if res.status != 0:
        raise RuntimeError(f"Programme linéaire non résolu : {res.message}")

    plans = {}
    for ev, (c0, d0, L) in zip(evs, blocks):
        net = np.zeros(K)
        net[ev.start:ev.end + 1] = res.x[c0:c0 + L] - res.x[d0:d0 + L]
        plans[ev.key] = net
    return plans, float(-res.fun)
