from dataclasses import replace
import unittest

import numpy as np

from flexpark.envir.safety import Limits, Port, schedule


def port(i, **kwargs):
    return replace(Port(i, 0, 0, 10, 18, 5, False, 0.34, 0.4, 25, 25, 0, 0, 10, 10, 1, 1, 20), **kwargs)


class SafetyTests(unittest.TestCase):
    def test_independent_budgets_are_safe_even_when_one_side_clips_to_zero(self):
        limit = Limits(3, 10, -3, 8, -15, 17)
        ports = [port(0), port(1), port(2, energy=30, can_export=True), port(3, energy=30, can_export=True)]
        actions = schedule(ports, [[limit]], np.zeros((4, 1)), np.ones((4, 1)), 0, 1, 0.02)
        import_a, export_a = np.maximum(actions, 0).sum() * 25, np.maximum(-actions, 0).sum() * 25
        self.assertAlmostEqual(import_a, 7, places=3)  # amp limit binds
        self.assertAlmostEqual(export_a, 15, places=3)  # kW limit binds
        for imported, exported in [(import_a, 0), (0, export_a), (import_a, export_a)]:
            self.assertEqual(limit.excess(3 + 0.4 * (imported - exported), 10 + imported - exported), (0, 0))

    def test_price_deferral_stops_at_declared_deadline(self):
        limit = Limits(0, 0, -10, 10, -25, 25)
        buy = np.array([[0.5, 0.05]])
        sell = np.zeros_like(buy)
        self.assertEqual(schedule([port(0, deadline=1)], [[limit, limit]], buy, sell, 0, 1, 0)[0], 0)
        self.assertAlmostEqual(schedule([port(0)], [[limit, limit]], buy, sell, 0, 1, 0)[0], 0.8, places=4)

    def test_idle_outside_and_subminimum_headroom(self):
        outside = Limits(0, 15, -10, 10, -20, 10)
        narrow = Limits(8, 20, -10, 9, -25, 25)
        ports = [port(0, charge_min=3), port(1, energy=30, can_export=True)]
        buy, sell = np.zeros((2, 1)), np.ones((2, 1))
        self.assertTrue(outside.idle_outside)
        np.testing.assert_array_equal(schedule(ports, [[outside]], buy, sell, 0, 1, 0), [0, 0])
        self.assertEqual(schedule(ports, [[narrow]], buy, sell, 0, 1, 0)[0], 0)

    def test_cheap_surplus_is_dispatched_only_with_consent_above_guarantee(self):
        limit = Limits(0, 0, -10, 10, -25, 25)
        buy = np.array([[0.1, 0.6]])
        sell = np.array([[0.1, 1.0]])
        consenting = port(0, energy=18, deadline=1, can_export=True)
        charge = schedule([consenting], [[limit, limit]], buy, sell, 0, 1, 0.02)[0]
        self.assertAlmostEqual(charge, 0.2, places=4)
        charged = replace(consenting, energy=18 + charge * 10)
        export = schedule([charged], [[limit]], buy[:, 1:], sell[:, 1:], 1, 1, 0.02)[0]
        self.assertLess(export, 0)
        self.assertGreaterEqual(charged.energy + export * 10, 18)
        self.assertEqual(schedule([replace(charged, can_export=False)], [[limit]], buy[:, 1:], sell[:, 1:],
                                  1, 1, 0.02)[0], 0)
