from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from flexpark.envir import FlexParkEnv
from flexpark.envir.flexpark_env import settle_energy
from flexpark.envir.drivers import DepartureParams


def ev(arrival=20, desired=30, start=0, departure=1):
    return SimpleNamespace(id=0, battery_capacity_at_arrival=arrival, desired_capacity=desired,
                           current_capacity=arrival, current_energy=0.0, battery_capacity=50,
                           min_battery_capacity=5, max_ac_charge_power=10, max_discharge_power=-10,
                           min_ac_charge_power=0, min_discharge_power=0, ev_phases=1,
                           charge_efficiency=1.0, discharge_efficiency=1.0,
                           time_of_arrival=start, time_of_departure=departure)


class FakeSimulator:
    """A fixture with EV2Gym ordering: dispatch, depart, refill, advance."""

    simulation_length = 4
    timescale = 60
    config = {"v2g_enabled": True}

    def reset(self, seed):
        self.reset_seed = seed
        self.current_step = 0
        self.first = ev()
        self.second = ev(start=2, departure=3)
        self.charging_stations = [SimpleNamespace(
            id=0, n_ports=1, charger_type="AC", connected_transformer=0, voltage=1000, phases=1,
            min_charge_current=0, max_charge_current=10, min_discharge_current=0, max_discharge_current=-10,
            evs_connected=[self.first])]
        self.transformers = [SimpleNamespace(voltage=1000, min_power=np.full(4, -10), max_power=np.full(4, 10),
                                             min_current=np.full(4, -10), max_current=np.full(4, 10),
                                             inflexible_load=np.zeros(4), solar_power=np.zeros(4))]
        self.charge_prices = np.array([[-0.1, -0.5, -0.1, -0.5]])
        self.discharge_prices = np.array([[0.1, 1.0, 0.1, 1.0]])
        return None, {}

    def step(self, actions):
        cs, tr = self.charging_stations[0], self.transformers[0]
        vehicle = cs.evs_connected[0]
        # Clip actual energy below the pilot to catch action-based settlement.
        energy = round(float(actions[0]) * 10, 5) * 0.8
        vehicle.current_energy = energy
        vehicle.current_capacity += energy
        cs.current_power_output = cs.current_total_amps = energy
        tr.current_power = tr.current_amps = energy + tr.inflexible_load[self.current_step]
        if self.current_step == 1:
            cs.evs_connected[0] = self.second
        if self.current_step == 3:
            cs.evs_connected[0] = None
        self.current_step += 1
        return None, -99_999, self.current_step == 4, False, {}


class RewardTests(unittest.TestCase):
    def test_signed_energy_and_negative_market_prices(self):
        result = settle_energy([2, -3, 1, -1], [0.4, 0.34, 0.4, 0.34], [-0.2, 9, 0.1, 9],
                               [9, 0.6, 9, -0.4], 0.05)
        for key, expected in dict(driver_revenue=-0.16, grid_purchase_cost=-0.3, grid_sale_revenue=1.4,
                                  wear_cost=0.35, charged_kwh=3, discharged_kwh=4).items():
            self.assertAlmostEqual(result[key], expected)

    def make_env(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        config = Path(folder.name) / "scenario.yaml"
        config.write_text("flexpark: {}", encoding="utf-8")

        def factory(path, seed):
            self.assertTrue(Path(path).is_absolute())
            self.assertEqual(seed, 7)
            return FakeSimulator()

        env = FlexParkEnv(config, simulator_factory=factory, base_price=0.4, wear_per_kwh=0.02,
                          shortfall_penalty=2.0)
        env.departure_params = DepartureParams(0, 0)
        return env

    def test_contract_discount_v2g_and_same_step_replacement(self):
        env = self.make_env()
        obs, mask = env.reset(7)
        self.assertEqual(env.sim.reset_seed, 7)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(obs.ndim, 1)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue(mask[0])
        self.assertEqual(env.profitable_offers().tolist(), [1])
        with patch("flexpark.envir.flexpark_env.sample_acceptance", return_value=True):
            _, mask, reward, done, info = env.step([1])
        self.assertFalse(done)
        self.assertFalse(mask[0])
        self.assertEqual(info["accepted"], 1)
        self.assertAlmostEqual(info["charged_kwh"], 8)
        self.assertAlmostEqual(reward, 8 * (0.34 - 0.10 - 0.02))

        # Give the accepted EV stored surplus; the replacement gets none of its tariff or energy.
        env.sim.first.current_capacity = 30
        _, mask, reward, _, info = env.step([1])
        self.assertTrue(mask[0])
        self.assertEqual(info["offers"], 0)
        self.assertEqual(info["departures"], 1)
        self.assertAlmostEqual(info["discharged_kwh"], 1.6)
        self.assertAlmostEqual(info["shortfall_kwh"], 0)
        self.assertAlmostEqual(info["original_shortfall_kwh"], 1.6)
        self.assertAlmostEqual(info["driver_revenue"], -1.6 * 0.34)
        self.assertAlmostEqual(reward, 1.6 * (1 - 0.34 - 0.02))
        self.assertEqual(env.sim.second.current_capacity, 20)

        with patch("flexpark.envir.flexpark_env.sample_acceptance", return_value=False):
            _, _, _, _, info = env.step([1])
        self.assertEqual(info["accepted"], 0)
        self.assertAlmostEqual(info["driver_revenue"], 8 * 0.4)
        env.sim.second.current_capacity = 32
        _, mask, _, done, info = env.step([1])
        self.assertTrue(done)
        self.assertFalse(mask[0])
        self.assertEqual(info["offers"], 0)
        self.assertEqual(info["discharged_kwh"], 0)

    def test_only_departures_pay_shortfall_and_idle_outside_is_reported(self):
        env = self.make_env()
        env.departure_params = DepartureParams(120, 0)  # declares step 3, actually leaves at 1
        obs, _ = env.reset(7)
        self.assertEqual(obs[5], 1.0)
        env.sim.transformers[0].inflexible_load[:2] = 12
        _, _, reward, done, info = env.step([0])
        self.assertFalse(done)
        self.assertEqual(reward, 0)
        self.assertEqual(info["shortfall_kwh"], 0)
        self.assertEqual(info["idle_outside_count"], 1)
        self.assertEqual(info["overload_kw"], 2)
        self.assertFalse(info["safety_violation"])
        _, _, reward, _, info = env.step([0])
        self.assertEqual(info["shortfall_kwh"], 10)
        self.assertEqual(reward, -20)

    def test_unexpected_actual_violation_ends_episode(self):
        env = self.make_env()
        env.reset(7)
        real_step = env.sim.step

        def violated_step(actions):
            result = real_step(actions)
            env.sim.transformers[0].current_amps = 12
            return result

        env.sim.step = violated_step
        _, _, _, done, info = env.step([0])
        self.assertTrue(done)
        self.assertTrue(info["safety_violation"])
        self.assertEqual(info["overload_a"], 2)

    def test_reset_after_completion_reproduces_the_day(self):
        env = self.make_env()
        original = env.reset(7)
        while not env.done:
            env.step([0])
        for before, after in zip(original, env.reset(7)):
            np.testing.assert_array_equal(before, after)

    def test_dispatch_does_not_peek_at_future_realized_net_load(self):
        env = self.make_env()
        env.reset(7)
        normal = env.step([0])[4]["actions"]
        env.reset(7)
        env.sim.transformers[0].inflexible_load[1:] = 100
        env.sim.transformers[0].solar_power[1:] = -200
        changed = env.step([0])[4]["actions"]
        np.testing.assert_array_equal(normal, changed)
