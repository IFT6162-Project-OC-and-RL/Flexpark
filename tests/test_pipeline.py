"""Régressions du pipeline : appariement, blocage des exports incohérents, modèles."""
import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ablations import paired_stats, validate_checks
import pipeline


def test_pairing_uses_identity_not_order():
    a = [dict(seed=0, date='a', J=3), dict(seed=1, date='b', J=8)]
    b = [dict(seed=1, date='b', J=4), dict(seed=0, date='a', J=1)]
    result = paired_stats(a, b)
    assert result['delta_J'] == 3
    assert result['se_delta_J'] == 1
    assert paired_stats(a[:1], b[1:])['se_delta_J'] is None
    with pytest.raises(ValueError):
        paired_stats(a, b[:1])
    with pytest.raises(ValueError):
        paired_stats(a + a, b + b)


@pytest.mark.parametrize('field,value', [('max_overload_kw', .1), ('max_ev_sum_gap', float('nan')),
                                       ('same_drivers_all_policies', False)])
def test_validation_rejects_invalid_campaign(field, value):
    checks = dict(max_reward_gap=0, max_ev_sum_gap=0, max_overload_kw=0,
                  v2g_without_contract_kwh=0, same_drivers_all_policies=True)
    validate_checks(checks)
    checks[field] = value
    with pytest.raises(ValueError):
        validate_checks(checks)


def test_model_selection_rejects_incompatible_config(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    config, drivers = tmp_path / 'public.yaml', tmp_path / 'drivers.yaml'
    config.write_text('ports: 10\n'); drivers.write_text('discount: 0.15\n')
    for steps, ports in [(10, 10), (20, 10), (1000, 50)]:
        folder = tmp_path / f'results/models/ppo_sb3_v2_public_{steps}_seed0'
        folder.mkdir(parents=True)
        (folder / 'model.zip').touch()
        (folder / 'metadata.json').write_text(json.dumps(dict(model_convention='flexpark-corrected-v2',
            config_yaml=f'ports: {ports}', drivers_yaml=drivers.read_text(), actual_timesteps=steps)))
    assert pipeline.select_model('ppo_sb3', config, drivers).name == 'ppo_sb3_v2_public_20_seed0'
