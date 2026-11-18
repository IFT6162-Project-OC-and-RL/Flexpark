"""Construction of the vendored physical simulator, without its controllers."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "EV2Gym-main"
STOCK = VENDOR / "ev2gym/example_config_files/V2GProfitPlusLoads.yaml"


def make_simulator(config_path, seed):
    # Use the checked-in simulator rather than an arbitrary installed version.
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from ev2gym.models.ev2gym_env import EV2Gym

    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.pop("inherit_workplace_preset", False):
        config = {**yaml.safe_load(STOCK.read_text(encoding="utf-8")), **config}
    if config.get("heterogeneous_ev_specs"):
        path = Path(config["ev_specs_file"])
        if not path.is_absolute():
            path = (VENDOR if path.parts[0] == "ev2gym" else config_path.parent) / path
        config["ev_specs_file"] = str(path.resolve())
    with TemporaryDirectory(prefix="flexpark-") as directory:
        resolved = Path(directory) / "scenario.yaml"
        resolved.write_text(yaml.safe_dump(config), encoding="utf-8")
        return EV2Gym(
            config_file=str(resolved), seed=seed, generate_rnd_game=True,
            state_function=lambda env: np.empty(0, dtype=np.float32),
            reward_function=lambda *_: 0.0, save_replay=False, save_plots=False,
        )
