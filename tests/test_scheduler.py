"""Small exact and event-ordering checks for the bay scheduler."""

from itertools import product
from unittest import TestCase

import numpy as np
import pandas as pd

from src.maintenance_cost import MaintenanceCosts
from src.scheduler import (
    ServiceRiskLimit, reliability_savings, replay_schedule, reserve, service_forecasts,
)


class SchedulerTests(TestCase):
    def test_solver_matches_enumeration_with_a_bay_already_occupied(self):
        savings = np.array([[10, 8, 6], [9, 4, 2], [5, 3, 1]])
        available = np.array([0, 1, 1, 1])
        duration = 2
        optimum = 0
        for choices in product(range(-1, savings.shape[1]), repeat=len(savings)):
            occupied = np.zeros(len(available))
            value = 0
            for engine, start in enumerate(choices):
                if start >= 0:
                    occupied[start:start + duration] += 1
                    value += savings[engine, start]
            if np.all(occupied <= available):
                optimum = max(optimum, value)
        schedule = reserve(savings, available, duration)
        self.assertEqual(schedule, [(0, 1)])
        self.assertEqual(sum(savings[engine, start] for engine, start in schedule), optimum)

    def test_failure_preempts_a_reserved_start(self):
        rows = pd.DataFrame({"engine_id": [7, 7], "cycle": [1, 2], "rul": [1, 0]})
        risk = pd.Series([0.2], index=[0])
        # At cycle 1, service at delay 1 has the lowest forecast cost.
        forecasts = pd.DataFrame([[30, 10, *([50] * 19)]], index=[0])
        events = replay_schedule(rows, risk, forecasts, bays=1, duration=2)
        self.assertEqual(events["event_cycle"].tolist(), [2])
        self.assertEqual(events["unplanned_failure"].tolist(), [True])

    def test_optimizer_defers_when_no_start_saves_money(self):
        self.assertEqual(reserve(np.array([[0, -1]]), np.ones(3), 2), [])

    def test_optimizer_does_not_book_through_a_full_bay(self):
        self.assertEqual(reserve(np.array([[5, 7]]), np.zeros(3), 2), [])

    def test_staggered_arrival_keeps_engine_age_and_fleet_time_separate(self):
        rows = pd.DataFrame({
            "engine_id": [7, 7, 9, 9, 9],
            "cycle": [1, 2, 1, 2, 3],
            "fleet_cycle": [1, 2, 2, 3, 4],
            "rul": [1, 0, 2, 1, 0],
        })
        risk = pd.Series([0.9, 0.9, 0.9], index=[0, 2, 3])
        forecasts = pd.DataFrame([[0, *([50] * 20)]] * 3, index=risk.index)
        events = replay_schedule(rows, risk, forecasts, bays=1, duration=2).set_index("engine_id")
        self.assertEqual(events.loc[7, "event_cycle"], 1)
        # The second engine enters after the initial plan and fails before the next replan.
        self.assertEqual(events.loc[9, "event_cycle"], 4)
        self.assertTrue(events.loc[9, "unplanned_failure"])

    def test_risk_limit_prioritizes_safe_booking_over_cost(self):
        costs = np.array([[-30, -10], [80, 20]])
        risk = np.array([[0., .20, .30], [0., .05, .05]])
        objective = reliability_savings(costs, risk, .10)
        self.assertEqual(reserve(objective, np.ones(3), 2), [(0, 0)])

    def test_infeasible_limit_preserves_capacity_and_reports_deferral(self):
        rows = pd.DataFrame({
            "engine_id": [7, 7, 9, 9], "cycle": [1, 2, 1, 2],
            "rul": [1, 0, 1, 0],
        })
        risk = pd.Series([.9, .9], index=[0, 2])
        costs = pd.DataFrame([[60, *([50] * 20)]] * 2, index=risk.index)
        by_delay = pd.DataFrame([[0, *([.9] * 20)]] * 2, index=risk.index)
        events = replay_schedule(rows, risk, costs, 1, 2,
                                 service_limit=ServiceRiskLimit(by_delay, .1))
        self.assertEqual(events["unplanned_failure"].tolist(), [False, True])
        self.assertEqual(events.attrs["planning_cycles_with_exceptions"], 1)
        self.assertEqual(events.attrs["forced_exceptions"], 1)

    def test_risk_equal_to_limit_is_allowed(self):
        savings = np.array([[2, 9]])
        risk = np.array([[0, 0.1, 0.2]])
        objective = reliability_savings(savings, risk, .1)
        self.assertEqual(reserve(objective, np.ones(3), 2), [(0, 1)])

    def test_unrestricted_limit_reproduces_cost_objective(self):
        savings = np.array([[2, -9], [12, 0]])
        risk = np.array([[0, 0.2, 0.5], [0, 0.7, 1]])
        np.testing.assert_array_equal(reliability_savings(savings, risk, 1.0), savings)

    def test_service_risk_counts_failures_on_the_proposed_start(self):
        costs, risk = service_forecasts(
            pd.Series([5.0]), pd.Series([5.0, 6.0]), pd.Series([2, 4]),
            MaintenanceCosts(),
        )
        self.assertEqual(risk.iloc[0, :5].tolist(), [0, 0, .5, .5, 1])
        self.assertEqual(costs.iloc[0, 2], 60_500)
