
import math

from dataclasses import dataclass
from pathlib import Path
import yaml
from flexpark.envir.contracts import Contract


import numpy as np


def sigmoid(u: float) -> float:
    if u >= 0 : 
        return 1 / (1 + math.exp(-u))
    else:
        e = math.exp(u)
        return e / (1 + e)


@dataclass(frozen=True)
class DriverParams:
    #coefficients du logit d'acceptation.

    beta0: float           # β0
    beta_discount: float   # β_δ  (1/€)
    beta_risk: float       # β_ρ  (1/kWh)


def load_driver_params(path: str | Path) -> DriverParams:
    
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

  
    acceptance = cfg["acceptance"]
    return DriverParams(
        beta0=float(acceptance["beta0"]),
        beta_discount=float(acceptance["beta_discount"]),
        beta_risk=float(acceptance["beta_risk"]),
    )



def acceptance_utility(
    contract: Contract, base_price: float, e_requested: float, params: DriverParams
) -> float:
    # l'utilisateur accepte le contrat  avec certains doutes. (il calcule ce qu'il gagne et ce qu'il perd)
    savings = contract.discount * base_price * e_requested       # € gagnés par le conducteur
    unguaranteed = (1 - contract.guarantee) * e_requested        # kWh qui ne sont plus garantis
    return params.beta0 + params.beta_discount * savings - params.beta_risk * unguaranteed



def acceptance_probability(
    contract: Contract, base_price: float, e_requested: float, params: DriverParams
) -> float:
    # applique une non linearité (sigmoïde) à l'utilité pour obtenir une probabilité d'acceptation entre 0 et 1.    
    u = acceptance_utility(contract, base_price, e_requested, params)
    
    return sigmoid(u)



def sample_acceptance(p: float, rng: np.random.Generator) -> bool:
    # tire la réponse du conducteur : a ~ Bernoulli(p).

    return bool(rng.random() < p)


@dataclass(frozen=True)
class DepartureParams:
    #bruit sur le départ déclaré, en minutes."""

    bias_minutes: float  
    std_minutes: float   

    def __post_init__(self) -> None:
        if self.std_minutes < 0:
            raise ValueError(f"std_minutes must be >= 0, got {self.std_minutes}")


def load_departure_params(path: str | Path) -> DepartureParams:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    departure = cfg["departure"]
    return DepartureParams(
        bias_minutes=float(departure["bias_minutes"]),
        std_minutes=float(departure["std_minutes"]),
    )


def declare_departure(
    t_arrival: int,
    t_departure: int,
    timescale: float,
    params: DepartureParams,
    rng: np.random.Generator,
    max_step: int | None = None,
) -> int:
    #eure de départ déclarée t̂_dep (en pas).

    #1. ε ~ N(bias, std²) en minutes, converti en pas : ε / timescale, arrondi.
    #2. t̂_dep = t_dep + ε_pas.
    #3. Bornes : on ne déclare pas un départ avant d'être resté au moins un pas
    #   (t̂_dep ≥ t_arr + 1), ni après la fin de la simulation (t̂_dep ≤ max_step).
    
    eps_minutes = rng.normal(params.bias_minutes, params.std_minutes)
    eps_steps = int(np.rint(eps_minutes / timescale))
    declared = max(t_departure + eps_steps, t_arrival + 1)
    if max_step is not None:
        declared = min(declared, max_step)
    return declared
