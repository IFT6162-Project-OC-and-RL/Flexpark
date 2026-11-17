from dataclasses import dataclass


def requested_energy(e_arrival: float, e_desired: float) -> float:
    # calcule l'energie demandée par le véhicule en fonction de l'énergie souhaitée et de l'énergie disponible à l'arrivée
    
    return max(0, e_desired - e_arrival)



@dataclass(frozen=True)
class Contract:
    name: str
    discount: float     
    guarantee: float  
    v2g_allowed: bool    # V2G permis ? (contrainte 25)

    def __post_init__(self) -> None:
        if not (0 <= self.discount < 1):
            raise ValueError(f"discount δ must be in [0, 1), got {self.discount}")

        if not (0 <= self.guarantee <= 1):
            raise ValueError(f"guarantee ρ must be in [0, 1], got {self.guarantee}")

        if not isinstance(self.v2g_allowed, bool):
            raise ValueError("v2g_allowed must be a boolean value")
        
       