"""Small exact and event-ordering checks for the bay scheduler."""

from itertools import product
from unittest import TestCase

import numpy as np
import pandas as pd

from src.scheduler import replay_schedule, reserve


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
