"""Check event ordering and arrival offsets in the queue policies."""

from unittest import TestCase

import pandas as pd

from src.capacity_replay import dispatch
from src.stress_policies import with_arrivals


class CapacityReplayTests(TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "engine_id": [1, 1, 2, 2, 2],
            "cycle": [1, 2, 1, 2, 3],
            "fleet_cycle": [1, 2, 2, 3, 4],
            "rul": [1, 0, 2, 1, 0],
        })

    def test_no_request_runs_to_failure(self):
        risk = pd.Series(0.2, index=[0, 2, 3])
        events, peak = dispatch(self.rows, risk, 1, 2, .5, "highest_risk")
        self.assertEqual(peak, 0)
        self.assertTrue(events["unplanned_failure"].all())
        self.assertTrue(events["request_cycle"].isna().all())

    def test_later_arrival_waits_on_fleet_clock(self):
        risk = pd.Series(0.9, index=[0, 2, 3])
        events, peak = dispatch(self.rows, risk, 1, 2, .5, "first_come")
        self.assertEqual(peak, 1)
        self.assertEqual(events["event_cycle"].tolist(), [1, 3])
        self.assertEqual(events["wait_cycles"].tolist(), [0, 1])

    def test_failure_wins_when_the_bay_frees_on_failure_cycle(self):
        risk = pd.Series(0.9, index=[0, 2, 3])
        events, _ = dispatch(self.rows, risk, 1, 3, .5, "first_come")
        self.assertEqual(events["event_cycle"].tolist(), [1, 4])
        self.assertEqual(events["unplanned_failure"].tolist(), [False, True])

    def test_arrival_offsets_must_cover_each_engine(self):
        with self.assertRaisesRegex(ValueError, "arrival offset"):
            with_arrivals(self.rows, pd.Series({1: 0}))

    def test_arrival_offsets_preserve_operating_age(self):
        shifted = with_arrivals(self.rows, pd.Series({1: 0, 2: 8}))
        self.assertEqual(shifted["fleet_cycle"].tolist(), [1, 2, 9, 10, 11])
        self.assertEqual(shifted["cycle"].tolist(), self.rows["cycle"].tolist())
