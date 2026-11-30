from dataclasses import dataclass


def requested_energy(e_arrival: float, e_desired: float) -> float:
    # Demande d’énergie positive, mesurée par rapport à l’énergie d’arrivée.

    return max(0, e_desired - e_arrival)


@dataclass(frozen=True)
class Contract:
    name: str
    discount: float
    guarantee: float
    v2g_allowed: bool    #  (contrainte 25)

    def __post_init__(self) -> None:
        if not (0 <= self.discount < 1):
            raise ValueError(f"discount δ must be in [0, 1), got {self.discount}")

        if not (0 <= self.guarantee <= 1):
            raise ValueError(f"guarantee ρ must be in [0, 1], got {self.guarantee}")

        if not isinstance(self.v2g_allowed, bool):
            raise ValueError("v2g_allowed must be a boolean value")

    def guaranteed_energy(self, e_arrival: float, e_requested: float) -> float:

        return e_arrival + self.guarantee * e_requested # equa 23)

    def price(self, base_price: float) -> float:
        # Prix par kWh paye par le conducteur : π^ch (1 − δ)  (terme a)
        return base_price * (1 - self.discount)


def default_contract() -> Contract:
    # Contrat standard : plein tarif, garantie totale et V2G interdit.
    return Contract(name="c0", discount=0.0, guarantee=1.0, v2g_allowed=False)


def flexible_contract(discount: float = 0.15, guarantee: float = 0.8) -> Contract:
    # Contrat flexible : rabais δ, garantie ρ et autorisation V2G.
    return Contract(name="c", discount=discount, guarantee=guarantee, v2g_allowed=True)
