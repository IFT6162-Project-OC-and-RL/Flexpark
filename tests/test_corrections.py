"""Tests de régression des corrections de novembre 2026 (F01–F13)."""
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from ev2gym.models.ev import EV, efficiency_at_current
from ev2gym.models.transformer import Transformer
from flexpark.baselines.lp_model import EVPlanInput, solve_charging_lp
from flexpark.baselines.mpc import MPC, ev_input, efficiencies, to_action, _limits
from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.envir.observation import build_observation
from flexpark.envir.observation_horizon import build_observation_horizon
from flexpark.envir.safety import project_actions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate import run_episode
from evaluate_methods import ForceOffer
from export_web import OfferOverride
from train import PenalizedReward


def vehicle(**kw):
    args = dict(id=0, location=0, battery_capacity_at_arrival=20.,
                time_of_arrival=1, time_of_departure=10, battery_capacity=50.,
                charge_efficiency=.9, discharge_efficiency=.9, transition_soc=1,
                min_battery_capacity=5., timescale=15)
    args.update(kw)
    return EV(**args)


def plan(**kw):
    args = dict(key='A', start=0, end=0, e0=10., e_min=0., cap=10.,
                p_ch=10., p_dis=0., e_target=10., target=0, price_driver=.4)
    args.update(kw)
    return EVPlanInput(**args)


def solve(ev, buy, sell, upper=100., lower=-100., wear=.05, penalty=1.):
    return solve_charging_lp([ev], np.array(buy), np.array(sell),
                             np.full((1, len(buy)), upper), np.full((1, len(buy)), lower),
                             1., wear, penalty)


@pytest.fixture(scope='module')
def shared_env():
    e = FlexParkEnv(ROOT/'configs/public_10.yaml', ROOT/'configs/drivers.yaml')
    yield e
    e.close()


@pytest.fixture
def env(shared_env):
    shared_env.reset(seed=0)
    return shared_env


def advance(env):
    while not any(ev is not None for ev in env.port_evs()):
        env.step(np.zeros(2*env.n_ports))
    return next((i, ev) for i, ev in enumerate(env.port_evs()) if ev is not None)


def test_signed_prices_observations_and_real_market(env):
    env.ev2gym.charge_prices[:] = .10
    assert build_observation(env)[1] == pytest.approx(-.10/env.base_price)
    assert build_observation_horizon(env)[2] == pytest.approx(-.10/env.base_price)
    env.reset(seed=29)
    assert np.min(-env.ev2gym.charge_prices[0]) == pytest.approx(-.02289)


def test_negative_purchase_price_is_profitable():
    flows, profit = solve(plan(e0=0, e_target=0, price_driver=0), [-.1], [-.1])
    assert flows['A'][0] == pytest.approx(10)
    assert profit == pytest.approx(.5)


def test_no_phantom_simultaneous_arbitrage():
    flows, profit = solve(plan(p_dis=10), [.1], [.5])
    assert flows['A'][0] == pytest.approx(0)
    assert profit == pytest.approx(0)


def test_profitable_v2g_still_possible_across_steps():
    flows, profit = solve(plan(end=1, target=1, p_dis=10), [.5,.1], [.5,.1])
    assert flows['A'].tolist() == pytest.approx([-10,10])
    assert profit == pytest.approx(3.)


@pytest.mark.parametrize('departure', [111,112,120])
def test_end_of_episode_guarantee(env, departure):
    i, ev = advance(env)
    x = ev_input(env, ev, env.port_station(i), 'A', 110, 0, departure, 2, 0,
                 ev.current_capacity, env.default)
    assert x.end == 1 and x.target == 1


def test_intermediate_horizon_is_not_liquidation(env):
    i, ev = advance(env)
    x = ev_input(env, ev, env.port_station(i), 'A', 15, 0, 112, 48, 2,
                 ev.current_capacity, env.default)
    assert x.target is None


def test_lp_respects_pilot_power_efficiency():
    flow, _ = solve(plan(e0=0, cap=100, e_target=0, p_ch=90, eta_ch=.9), [.1], [.1], upper=40)
    assert flow['A'][0] == pytest.approx(36.)


def test_shared_station_limit():
    evs = [plan(key=k, e0=0, cap=100, e_target=0, station=0, station_ch=6.) for k in ['A','B']]
    flows, _ = solve_charging_lp(evs,np.array([.1]),np.array([.1]),np.array([[100.]]),
                                 np.array([[-100.]]),1.,.05,1.)
    assert sum(x[0] for x in flows.values()) == pytest.approx(6.)


def test_signed_network_interval_requires_compensation():
    flows, _ = solve(plan(p_dis=10, e_target=0), [.1],[.1],upper=-5,lower=-85)
    assert flows['A'][0] <= -5 + 1e-8


def test_no_vehicle_cannot_compensate_fixed_overload():
    with pytest.raises(RuntimeError):
        solve_charging_lp([], np.array([.1]),np.array([.1]),np.array([[-5.]]),
                          np.array([[-85.]]),1.,.05,1.)


@pytest.mark.parametrize('upper,lower,expected', [(-5,-85,-5),(85,5,5)])
def test_signed_projection(upper, lower, expected):
    a = project_actions(np.array([0.]),np.array([True]),np.array([True]),
                        np.array([11.]),np.array([11.]),np.array([22.]),np.array([22.]),
                        np.array([0]),np.array([upper]),np.array([lower]))
    assert a[0]*22 == pytest.approx(expected)


@pytest.mark.parametrize('fixed,consent,expected_violation', [(45.,True,False),(45.,False,True),(80.,True,True),(-45.,True,False)])
def test_fixed_overload_actual_physics(env, fixed, consent, expected_violation):
    i, ev = advance(env)
    # One available session, far from the energy bounds, with non-unit efficiency.
    ev.current_capacity = 20.
    ev.battery_capacity = 50.
    ev.min_battery_capacity = 5.
    ev.transition_soc = 1.
    ev.charge_efficiency = ev.discharge_efficiency = .9
    ev.max_ac_charge_power = 11.
    ev.max_discharge_power = -11.
    ev.flex_contract = env.flexible if consent else env.default
    ev.flex_e_guaranteed = 20.
    tr = env.ev2gym.transformers[0]
    tr.inflexible_load[:] = fixed
    tr.solar_power[:] = 0.
    tr.max_power[:] = 40.
    tr.min_power[:] = -40.
    _, _, _, _, info = env.step(np.zeros(2*env.n_ports))
    if expected_violation:
        assert info['network_violation_kw'] > 1.
    else:
        assert info['network_violation_kw'] < 1e-5
    if not consent:
        assert ev.current_energy >= 0


@pytest.mark.parametrize('ch,dis', [(.9,{0:90,32:90}),({0:90,32:90},.9),({10:80,20:90},{10:80,20:90})])
def test_efficiency_mixed_types_and_energy_conservation(ch, dis):
    ev = vehicle(charge_efficiency=ch, discharge_efficiency=dis)
    for amps in [10.123,-5.456,7.89,-4.321]:
        before=ev.current_capacity
        energy, _=ev.step(amps,400,3)
        assert ev.current_capacity-before == pytest.approx(energy,abs=1e-12)


def test_missing_efficiency_key_uses_interpolation():
    assert efficiency_at_current({10:80,20:90},15)==pytest.approx(.85)
    assert efficiency_at_current({999:90},16)==pytest.approx(.9)
    assert efficiency_at_current({10:80,20:90},-15)==pytest.approx(.85)


@pytest.mark.parametrize('eff', [{}, {10:0}, {10:101}, 0, float('nan')])
def test_invalid_efficiencies_rejected(eff):
    with pytest.raises(ValueError):efficiency_at_current(eff,10)


def test_efficiency_planner_matches_simulator(env):
    i, ev=advance(env);ev.charge_efficiency={999:90}
    assert efficiencies(ev,env.port_station(i))[0]==pytest.approx(.9)


def test_transformer_seed_follows_reset_across_instances(env):
    other=FlexParkEnv(ROOT/'configs/public_10.yaml', ROOT/'configs/drivers.yaml')
    try:
        other.reset(seed=0)
        assert env.ev2gym.tr_seed==other.ev2gym.tr_seed==0
        env.reset(seed=37)
        assert env.ev2gym.tr_seed==37
    finally:other.close()


def test_explicit_transformer_seed_stays_fixed(tmp_path):
    cfg=yaml.safe_load((ROOT/'configs/public_10.yaml').read_text());cfg['tr_seed']=77
    path=tmp_path/'cfg.yaml';path.write_text(yaml.safe_dump(cfg))
    env=FlexParkEnv(path,ROOT/'configs/drivers.yaml')
    try:
        for seed in [0,1]:
            env.reset(seed=seed);assert env.ev2gym.tr_seed==77
    finally:env.close()


def test_reverse_overload_metric():
    tr=Transformer.__new__(Transformer)
    tr.current_step=0;tr.max_power=np.array([40.]);tr.min_power=np.array([-40.]);tr.current_power=-45.
    assert tr.get_how_overloaded()==pytest.approx(5.)


@pytest.mark.parametrize('wrapper', [ForceOffer, OfferOverride])
def test_learned_offers_are_preserved(wrapper):
    action=np.array([-.3,.7,.2,-.5])
    policy=SimpleNamespace(name='fake',act=lambda env:action)
    result=wrapper(policy,'learned').act(SimpleNamespace(n_ports=2))
    np.testing.assert_array_equal(result,action)
    result[0]=1
    assert action[0]==-.3  # wrapper must not mutate the original action


def test_evaluator_handles_truncation_and_uses_accounting_terms():
    class Truncated:
        def reset(self,seed=None):self.calls=0
        def step(self,action):
            self.calls+=1
            assert self.calls==1
            return None, -999., False, True, dict(terms=dict(payment=4.,grid=-1.,wear=.5,penalty=2.),
                                                  cost=2.,overload_kw=0.,events=[])
    result=run_episode(Truncated(),SimpleNamespace(act=lambda env:None),0)
    assert result['J']==pytest.approx(.5)


@pytest.mark.parametrize('action', [np.zeros(3),np.full(20,np.nan),np.full(20,np.inf)])
def test_invalid_action_rejected_before_contract_decision(env,action):
    with pytest.raises(ValueError):env.step(action)


def test_terminal_arrival_not_admitted(env):
    sim=env.ev2gym
    ev=deepcopy(sim.EVs_profiles[0]);ev.time_of_arrival=sim.simulation_length
    ev.time_of_departure=sim.simulation_length+1
    sim.EVs_profiles=[ev];sim.total_evs_spawned=0
    sim.current_step=sim.simulation_length-1
    for cs in sim.charging_stations:cs.current_step=sim.current_step
    obs,_,terminated,_,info=env.step(np.zeros(2*env.n_ports))
    assert terminated and np.all(np.isfinite(obs))
    assert not any(e['type']=='arrival' for e in info['events'])


def test_mpc_solver_failure_fallback_is_visible(env,monkeypatch):
    advance(env)
    def fail(*args,**kwargs):raise RuntimeError('infeasible fixture')
    monkeypatch.setattr('flexpark.baselines.mpc.solve_charging_lp',fail)
    mpc=MPC()
    with pytest.warns(RuntimeWarning,match='fallback'):
        action=mpc.act(env)
    assert mpc.solver_failures==1 and np.all(np.isfinite(action))


@pytest.mark.parametrize('kwargs',[dict(horizon=0),dict(margin_steps=-1),dict(penalty_weight=-1)])
def test_invalid_mpc_settings(kwargs):
    with pytest.raises(ValueError):MPC(**kwargs)


def test_config_50_is_executable():
    e=FlexParkEnv(ROOT/'configs/workplace_50.yaml',ROOT/'configs/drivers.yaml')
    try:
        obs,_=e.reset(seed=0)
        assert e.n_ports==50 and obs.shape==(253,)
        assert max(e.ev2gym.transformers[0].max_power)==200
        e.step(np.zeros(100))
    finally:e.close()


def test_plan_is_not_rescaled_when_nominal_model_is_exact(env):
    i,ev=advance(env);cs=env.port_station(i)
    ev.current_capacity=10.;ev.battery_capacity=100.;ev.min_battery_capacity=5.
    ev.charge_efficiency=ev.discharge_efficiency=.9;ev.transition_soc=1.
    ev.flex_contract=env.default
    t=env.ev2gym.current_step
    x=ev_input(env,ev,cs,'A',t,0,t,1,0,10.,env.default)
    up,lo=_limits(env,t,1)
    flows,_=solve_charging_lp([x],np.array([.1]),np.array([.1]),up,lo,env.dt_hours,.05,1.)
    desired=np.zeros(env.n_ports);desired[i]=flows['A'][0]
    action=to_action(env,desired)
    safe=env._safe_powers(action)
    np.testing.assert_allclose(safe,action,atol=1e-9)
