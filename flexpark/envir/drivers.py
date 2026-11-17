
import math

from dataclasses import dataclass
from pathlib import Path
import yaml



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
    """Lit la section `acceptance` du YAML et renvoie un DriverParams."""
    
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

  
    acceptance = cfg["acceptance"]
    return DriverParams(
        beta0=float(acceptance["beta0"]),
        beta_discount=float(acceptance["beta_discount"]),
        beta_risk=float(acceptance["beta_risk"]),
    )

