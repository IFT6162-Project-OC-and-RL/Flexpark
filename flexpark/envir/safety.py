
import numpy as np

_MARGIN = 1e-3


def project_actions(   actions: np.ndarray,   present: np.ndarray,   v2g_allowed: np.ndarray,  ev_max_charge_kw: np.ndarray,
    ev_max_discharge_kw: np.ndarray,
    port_max_charge_kw: np.ndarray,
    port_max_discharge_kw: np.ndarray,
    port_transformer: np.ndarray,
    tr_upper_kw: np.ndarray,
    tr_lower_kw: np.ndarray,
) -> np.ndarray:
    
    # le but de cette methode est de s'assurer que les contraintes des vehicules sont bien respectées.
    # Chaque étape produit une nouvelle variable : on peut afficher chacune pour suivre la correction.

    # 1. Nettoyage : valeurs invalides (nan) -> 0, puis tout dans [-1, 1]
    a_propre = np.clip(np.nan_to_num(np.asarray(actions, dtype=float), nan=0.0), -1.0, 1.0)

    # 2. (21-22) port vide -> 0
    a_ports = np.where(present, a_propre, 0.0)

    # 3. (25) pas de V2G sans contrat : on supprime la partie négative
    a_v2g = np.where(v2g_allowed, a_ports, np.maximum(a_ports, 0.0))

    # 4. (15-16) limite du VE, exprimée en fraction de la borne.
    #    apres cette etape : puissance demandée >= puissance réelle.
    with np.errstate(divide="ignore", invalid="ignore"):
        cap_ch = np.where(port_max_charge_kw > 0, ev_max_charge_kw / port_max_charge_kw, 0.0)
        cap_dis = np.where(port_max_discharge_kw > 0, ev_max_discharge_kw / port_max_discharge_kw, 0.0)
    a_ve = np.clip(a_v2g, -np.minimum(cap_dis, 1.0), np.minimum(cap_ch, 1.0))

    # 5. (20) transformateur : si la somme dépasse, on réduit tout le monde
    #    dans la même proportion (personne n'est privilégié).
    #    Ici a_finale est mise à jour dans la boucle : un passage par transformateur,
    #    chacun ne touche que SES ports (masque on_w).
    a_finale = a_ve.copy()
    for w in range(len(tr_upper_kw)):
        on_w = port_transformer == w
        # A signed residual interval may require active compensation of fixed loads.
        # Best effort if there is not enough permitted power; the wrapper reports
        # the actual residual violation after checking battery physics.
        if tr_upper_kw[w] < 0 or tr_lower_kw[w] > 0:
            sign = -1.0 if tr_upper_kw[w] < 0 else 1.0
            caps = np.minimum(cap_dis, 1.0) if sign < 0 else np.minimum(cap_ch, 1.0)
            caps = np.where(present & (v2g_allowed if sign < 0 else True), caps, 0.0)
            rated = port_max_discharge_kw if sign < 0 else port_max_charge_kw
            available = float(np.sum(np.where(on_w, caps * rated, 0.0)))
            required = -float(tr_upper_kw[w]) if sign < 0 else float(tr_lower_kw[w])
            fraction = min(1.0, required / available) if available > 0 else 0.0
            a_finale[on_w] = sign * caps[on_w] * fraction
            continue

        charge_kw = float(np.sum(np.where(on_w & (a_finale > 0), a_finale, 0.0) * port_max_charge_kw))
        upper = max(float(tr_upper_kw[w]), 0.0) * (1 - _MARGIN)
        if charge_kw > upper:
            a_finale = np.where(on_w & (a_finale > 0), a_finale * (upper / charge_kw), a_finale)

        discharge_kw = float(np.sum(np.where(on_w & (a_finale < 0), -a_finale, 0.0) * port_max_discharge_kw))
        lower = max(-float(tr_lower_kw[w]), 0.0) * (1 - _MARGIN)
        if discharge_kw > lower:
            a_finale = np.where(on_w & (a_finale < 0), a_finale * (lower / discharge_kw), a_finale)

    return a_finale
