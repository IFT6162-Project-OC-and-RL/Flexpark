#construit ce que l'agent voit à chaque pas de 15 minutes : un vecteur de 53 nombres.
#les 3 premiers décrivent la situation générale : le moment de la journée, le prix actuel et le prix moyen de l'heure qui vient (divisés par le prix payé par le conducteur).
# viennent ensuite 5 nombres par prise : voiture présente ?, offre à décider ?, énergie encore due, temps avant le départ annoncé, V2G permis ?

import numpy as np

GLOBAL_SIZE = 3 # nombres de variables globales
PORT_FEATURES = 5 # nombre de port par prise
PRICE_LOOKAHEAD = 4          # 4 pas de 15 min = l'heure suivante


def observation_size(n_ports: int) -> int:
    return GLOBAL_SIZE + n_ports * PORT_FEATURES


def build_observation(fenv) -> np.ndarray:
   
   
    sim = fenv.ev2gym
    t, T = sim.current_step, sim.simulation_length
    t_idx = min(t, T - 1)                         # après le dernier pas, on garde le dernier prix

    # partie globale 
    prices = np.abs(sim.charge_prices[0])         # EV2Gym stocke les prix d'achat en négatif
    price_now = prices[t_idx]
    price_next = prices[t_idx + 1: t_idx + 1 + PRICE_LOOKAHEAD]
    price_next_mean = price_next.mean() if len(price_next) else price_now
    global_part = [t / T, price_now / fenv.base_price, price_next_mean / fenv.base_price]

    #  un bloc par port 
    ports = np.zeros((fenv.n_ports, PORT_FEATURES))
    for i, ev in enumerate(fenv.port_evs()):
        if ev is None:
            continue                             
        pending = ev.flex_contract is None
        # tant que l'offre n'est pas décidée, on raisonne avec la garantie de c0
        e_star = ev.flex_e_star_c0 if pending else ev.flex_e_guaranteed
        v2g = 0.0 if pending else float(ev.flex_contract.v2g_allowed)
        departure = ev.time_of_departure if fenv.reveal_true_departure else ev.flex_declared_departure
        ports[i] = [
            1.0,
            float(pending),
            (e_star - ev.current_capacity) / ev.battery_capacity,
            (departure - t) / T,
            v2g,
        ]

    return np.concatenate([global_part, ports.ravel()]).astype(np.float32)
