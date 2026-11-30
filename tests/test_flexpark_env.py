"""Tests d’intégration de l’environnement FlexParkEnv."""

import os
from pathlib import Path

import yaml

from flexpark.envir.flexpark_env import make_ev2gym_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "workplace_10.yaml"


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_ev_specs_path_is_resolved():
    path = make_ev2gym_config(_load(CONFIG))
    try:
        specs = _load(path)["ev_specs_file"]
        assert os.path.isabs(specs)
        assert os.path.isfile(specs)                     # le fichier existe vraiment
        assert specs.endswith("ev_specs_v2g_enabled2024.json")
    finally:
        os.remove(path)


def test_other_keys_are_kept():
    cfg = _load(CONFIG)
    path = make_ev2gym_config(cfg)
    try:
        written = _load(path)
        assert written["number_of_charging_stations"] == 10
        assert written["flexpark"] == cfg["flexpark"]
    finally:
        os.remove(path)


def test_caller_dict_is_not_modified():
    cfg = _load(CONFIG)
    path = make_ev2gym_config(cfg)
    os.remove(path)
    assert cfg["ev_specs_file"] == "ev_specs_v2g_enabled2024.json"


from flexpark.envir.flexpark_env import FlexParkEnv

DRIVERS = ROOT / "configs" / "drivers.yaml"


def test_env_construction():
    env = FlexParkEnv(CONFIG, DRIVERS)
    try:
        assert env.n_ports == 10
        assert env.action_space.shape == (20,)            # 10 offres + 10 puissances
        assert env.base_price == 0.40
        assert env.flexible.v2g_allowed
        assert env.timescale == 15
    finally:
        env.close()


def test_close_removes_temp_config():
    env = FlexParkEnv(CONFIG, DRIVERS)
    path = env._ev2gym_config
    assert os.path.exists(path)
    env.close()
    assert not os.path.exists(path)
