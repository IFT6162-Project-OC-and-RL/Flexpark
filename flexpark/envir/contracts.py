from dataclasses import dataclass


def requested_energy(e_arrival: float, e_desired: float) -> float:
    # calcule l'energie demandée par le véhicule en fonction de l'énergie souhaitée et de l'énergie disponible à l'arrivée
    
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
    #c0 : prix plein, garantie totale, pas de V2G.
    return Contract(name="c0", discount=0.0, guarantee=1.0, v2g_allowed=False)


def flexible_contract(discount: float = 0.15, guarantee: float = 0.8) -> Contract:
    #c : rabais δ contre garantie ρ et permission V2G."""
    return Contract(name="c", discount=discount, guarantee=guarantee, v2g_allowed=True)
