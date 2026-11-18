from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from flexpark.envir.dispatch import PORT_FEATURES
from flexpark.envir.drivers import DepartureParams
from flexpark.envir.flexpark_env import DispatchEnv, ResidualDispatchEnv


def vehicle(start=0, departure=2, energy=20, target=30, **overrides):
    spec = dict(
        time_of_arrival=start, time_of_departure=departure, battery_capacity_at_arrival=energy,
        desired_capacity=target, current_capacity=energy, current_energy=0.0,
        battery_capacity=50, min_battery_capacity=5, max_ac_charge_power=10,
        max_discharge_power=-10, min_ac_charge_power=0, min_discharge_power=0,
        ev_phases=1, charge_efficiency=1.0, discharge_efficiency=1.0,
    )
    return SimpleNamespace(**(spec | overrides))


class Simulator:
    """Minimal read-only interface for dispatch: no simulator policy helpers."""

    simulation_length = 4
    timescale = 60

    def __init__(self, initial, replacements=None, *, fraction=1, v2g=True):
        self.initial = initial
        self.replacements = replacements or {}
        self.fraction = fraction
        self.config = {'v2g_enabled': v2g}

    def reset(self, seed):
        self.current_step = 0
        self.charging_stations = [SimpleNamespace(
            id=i, n_ports=1, charger_type='AC', connected_transformer=0, voltage=1000, phases=1,
            min_charge_current=0, max_charge_current=10, min_discharge_current=0,
            max_discharge_current=-10, evs_connected=[ev]) for i, ev in enumerate(self.initial)]
        self.transformers = [SimpleNamespace(
            voltage=1000, min_power=np.full(4, -10.), max_power=np.full(4, 10.),
            min_current=np.full(4, -10.), max_current=np.full(4, 10.),
            inflexible_load=np.zeros(4), solar_power=np.zeros(4))]
        self.charge_prices = np.tile([-0.5, -0.1, -0.4, -0.5], (len(self.initial), 1))
        self.discharge_prices = np.tile([1.0, 0.1, 0.1, 0.1], (len(self.initial), 1))

    def step(self, actions):
        t = self.current_step
        tr = self.transformers[0]
        tr.current_power = tr.current_amps = tr.inflexible_load[t] + tr.solar_power[t]
        for i, cs in enumerate(self.charging_stations):
            ev = cs.evs_connected[0]
            actual = 0.0
            if ev is not None:
                amps = round(actions[i], 5) * 10
                spec = ev.charge_efficiency if amps >= 0 else ev.discharge_efficiency
                efficiency = spec.get(round(abs(amps)), 1) / 100 if isinstance(spec, dict) else spec
                actual = amps * efficiency * self.fraction
                ev.current_energy = actual
                ev.current_capacity += actual
                if ev.time_of_departure == t:
                    cs.evs_connected[0] = None
            cs.current_power_output = cs.current_total_amps = actual
            tr.current_power += actual
            tr.current_amps += actual
            if (t + 1, i) in self.replacements:
                cs.evs_connected[0] = self.replacements[t + 1, i]
        self.current_step += 1
        return None, -999.0, self.current_step == self.simulation_length, False, {}


class DispatchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / 'scenario.yaml'
        self.config.write_text('flexpark: {}', encoding='utf-8')
        self.drivers = Path(directory.name) / 'drivers.yaml'
        self.drivers.write_text(
            'contract: {discount: 0.15, guarantee: 0.8}\n'
            'acceptance: {beta0: 0, beta_discount: 0, beta_risk: 0}\n'
            'departure: {bias_minutes: 0, std_minutes: 0}\n', encoding='utf-8')

    def make_env(self, simulator, *, bias=0):
        env = DispatchEnv(self.config, driver_config_path=self.drivers,
                          simulator_factory=lambda path, seed: simulator)
        env.departure_params = DepartureParams(bias, 0)
        return env

    def features(self, obs, port=0):
        width = len(PORT_FEATURES)
        return dict(zip(PORT_FEATURES, obs[2 + port * width:2 + (port + 1) * width]))

    @patch('flexpark.envir.flexpark_env.sample_acceptance', return_value=True)
    def test_zero_residual_reproduces_charge_only_over_a_day(self, _):
        teacher = self.make_env(Simulator([vehicle()]))
        student = ResidualDispatchEnv(self.config, driver_config_path=self.drivers,
                                      simulator_factory=lambda path, seed: Simulator([vehicle()]))
        teacher.reset(3)
        student.reset(3)
        while not teacher.done:
            (_, _, expected, done, direct) = teacher.step(teacher.baseline_actions(False))
            (_, _, reward, terminal, residual) = student.step([0])
            np.testing.assert_array_equal(residual['actions'], direct['actions'])
            self.assertEqual((reward, terminal), (expected, done))

    @patch('flexpark.envir.flexpark_env.sample_acceptance', side_effect=[True, False, False])
    def test_automatic_contracts_once_and_visit_settlement(self, accept):
        env = self.make_env(Simulator([vehicle(target=25, departure=1), vehicle(target=20), None],
                                      {(2, 0): vehicle(start=2, departure=3)}, fraction=0.8))
        obs, mask = env.reset(11)
        self.assertEqual(accept.call_count, 2)  # includes zero requested kWh
        self.assertEqual(obs.ndim, 1)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, [True, True, False])
        self.assertAlmostEqual(self.features(obs)['tariff'], 0.34)
        self.assertEqual(self.features(obs)['target_kwh'], 24)
        self.assertAlmostEqual(self.features(obs, 1)['tariff'], 0.40)

        _, _, reward, _, info = env.step([1, -1, 1])
        self.assertEqual(info['offered_ports'], [0, 1])
        self.assertEqual(info['accepted_ports'], [0])
        self.assertEqual(info['visits'], 2)
        np.testing.assert_array_equal(info['actions'], [1, 0, 0])
        self.assertAlmostEqual(info['customer_savings'], 8 * 0.06)
        self.assertAlmostEqual(reward, 8 * (0.34 - 0.50 - 0.02))

        obs, mask, _, _, info = env.step([-0.2, 0, 0])
        self.assertEqual(accept.call_count, 3)  # replacement resolved before observation
        self.assertEqual(info['offers'], 0)
        self.assertAlmostEqual(info['discharged_kwh'], 1.6)
        self.assertAlmostEqual(info['customer_savings'], -1.6 * 0.06)
        self.assertAlmostEqual(info['departure_visits'][0]['net_delivered_kwh'], 6.4)
        self.assertAlmostEqual(info['departure_visits'][0]['customer_savings'], 6.4 * 0.06)
        self.assertTrue(mask[0])
        self.assertEqual(self.features(obs)['target_kwh'], 30)  # declined: full request
        _, _, _, _, info = env.step([-1, 0, 0])
        self.assertEqual(info['offered_ports'], [0])
        self.assertEqual(info['accepted_ports'], [])
        self.assertNotEqual(info['arrival_visits'][0]['visit_id'], 1)
        self.assertEqual(info['discharged_kwh'], 0)

    @patch('flexpark.envir.flexpark_env.sample_acceptance', return_value=True)
    def test_two_gross_budgets_and_quantization(self, _):
        env = self.make_env(Simulator([vehicle(departure=1), vehicle(), vehicle(energy=40, current_capacity=45)]))
        env.reset(3)
        tr = env.sim.transformers[0]
        tr.max_power[0], tr.max_current[0] = 7.00009, 6.00009
        tr.min_power[0], tr.min_current[0] = -4.12349, -6.0
        request = np.array([2, 1, -1.])
        _, _, _, done, info = env.step(request)
        np.testing.assert_array_equal(request, [2, 1, -1])
        np.testing.assert_array_equal(info['actions'], [0.6, 0, -0.41234])
        np.testing.assert_allclose(info['transformer_gross'][0], [[6, 6], [4.1234, 4.1234]])
        self.assertFalse(done)
        self.assertFalse(info['safety_violation'])

    @patch('flexpark.envir.flexpark_env.sample_acceptance', return_value=True)
    def test_minimum_pilot_ev_limit_battery_and_disabled_v2g(self, accept):
        env = self.make_env(Simulator([
            vehicle(energy=49.75), vehicle(min_ac_charge_power=3),
            vehicle(max_ac_charge_power=2.34567), None], v2g=False))
        obs, _ = env.reset(3)
        self.assertEqual(accept.call_count, 3)
        self.assertEqual(self.features(obs)['accepted'], 1)
        self.assertEqual(self.features(obs)['can_export'], 0)
        for bad in ([1], [1, 1, 1, np.nan]):
            with self.assertRaises(ValueError):
                env.step(bad)
        _, _, _, _, info = env.step([1, 0.299999, 1, -1])
        np.testing.assert_array_equal(info['actions'], [0.025, 0, 0.23456, 0])
        self.assertEqual(env.sim.initial[0].current_capacity, 50)
        _, _, _, _, info = env.step([-1, 0, 0, 0])
        self.assertEqual(info['discharged_kwh'], 0)

    @patch('flexpark.envir.flexpark_env.sample_acceptance', return_value=True)
    def test_recharge_is_shared_and_early_departure_is_a_shortfall(self, _):
        env = self.make_env(Simulator([vehicle(departure=0), vehicle(departure=0)]))
        env.reset(3)
        for ev in env.sim.initial:
            ev.current_capacity = 28
        _, _, reward, done, info = env.step([-1, -1])
        np.testing.assert_array_equal(info['export_floors_kwh'], [24, 24])
        np.testing.assert_array_equal(info['actions'], [-0.4, -0.4])
        self.assertEqual(info['discharged_kwh'], 8)
        self.assertEqual(info['shortfall_kwh'], 8)
        self.assertEqual(info['original_shortfall_kwh'], 12)
        self.assertAlmostEqual(reward, 8 * (1 - 0.34 - 0.02) - 8)
        self.assertFalse(done)
        self.assertFalse(info['safety_violation'])

    @patch('flexpark.envir.flexpark_env.sample_acceptance', return_value=True)
    def test_baselines_are_price_aware_and_ignore_future_realized_load(self, _):
        outputs = []
        for changed in (False, True):
            env = self.make_env(Simulator([vehicle()]))
            env.reset(3)
            tr = env.sim.transformers[0]
            if changed:
                tr.inflexible_load[1:] = 100
                tr.solar_power[1:] = -200
                tr.max_power[1:] = 0  # outside the announcement window
            self.assertEqual(env.baseline_actions(False)[0], 0)  # defer until cheaper slot
            proposal = env.baseline_actions(True)
            self.assertLess(proposal[0], 0)
            _, _, _, _, info = env.step(proposal)
            self.assertLess(info['actions'][0], 0)
            self.assertGreater(info['actions'][0], proposal[0])
            outputs.append(info['actions'])
            if not changed:
                self.assertGreater(env.baseline_actions(False)[0], 0)
        np.testing.assert_array_equal(*outputs)

    def test_physical_excursions_and_terminal_mask(self):
        env = self.make_env(Simulator([vehicle()]))
        env.reset(3)
        tr = env.sim.transformers[0]
        tr.inflexible_load[0] = 12
        _, _, _, done, info = env.step([1])
        self.assertEqual(info['actions'][0], 0)
        self.assertEqual(info['idle_overload_kw'], 2)
        self.assertFalse(done)

        step = env.sim.step

        def excursion(actions):
            result = step(actions)
            tr.current_amps = 11
            return result

        env.sim.step = excursion
        _, mask, _, done, info = env.step([0])
        self.assertTrue(done)
        self.assertFalse(mask.any())
        self.assertTrue(info['safety_violation'])
        self.assertEqual(info['overload_a'], 1)
