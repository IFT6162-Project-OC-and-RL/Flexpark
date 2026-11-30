"""Provenance for corrected experiments; historical results are not overwritten."""
from pathlib import Path
import hashlib
import importlib.metadata
import sys

MODEL_CONVENTION = "flexpark-corrected-v2"


def provenance(config, drivers, env):
    root = Path(__file__).resolve().parents[1]
    files = sorted([*root.joinpath('flexpark').rglob('*.py'),
                    *root.joinpath('scripts').glob('*.py'),
                    *root.joinpath('EV2Gym-main/ev2gym').rglob('*.py')])
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    versions = {}
    for name in ('numpy', 'scipy', 'gymnasium', 'stable-baselines3', 'torch'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "model_convention": MODEL_CONVENTION,
        "source_sha256": digest.hexdigest(),
        "config_yaml": Path(config).read_text(),
        "drivers_yaml": Path(drivers).read_text(),
        "episode_hours": env.simulation_length * env.dt_hours,
        "versions": versions, "python": sys.version,
    }
