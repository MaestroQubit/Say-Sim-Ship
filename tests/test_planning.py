import unittest
from unittest.mock import patch

import numpy as np

from brain.pathfinder import find_route
from brain.planner import load_arena, plan_text
from demo import SimRobot
from nlp.intent_model import IntentModel


class PlanningTests(unittest.TestCase):
    def test_route_uses_waypoints_around_obstacle(self):
        arena = load_arena()
        route = find_route(arena, [0.5, 1.5], [2.5, 1.5])
        self.assertGreater(len(route), 1)
        self.assertEqual(route[-1], [2.5, 1.5])

    def test_unreachable_goal_returns_no_route(self):
        arena = {
            "size": 2.0,
            "boxes": [(1.0, 1.0, 0.2, 2.0)],
        }
        self.assertEqual(find_route(arena, [0.5, 1.0], [1.5, 1.0]), [])

    def test_invalid_route_endpoint_is_rejected(self):
        with self.assertRaises(ValueError):
            find_route(load_arena(), [np.nan, 0.5], [1.0, 1.0])

    def test_sim_robot_reports_unreachable_without_duplicate_results(self):
        robot = SimRobot(load_arena(), randomize=False)
        with patch("demo.find_route", return_value=[]):
            result = robot.drive(None, [("red", [2.6, 2.6])])
        self.assertEqual(result, [("red", "unreachable (no safe route)")])

    def test_stop_after_destination_is_reported(self):
        model = IntentModel.load("models/intent_model.npz")
        _parsed, goals, message = plan_text(
            model, "go to the red box then stop", load_arena()
        )
        self.assertEqual(goals, [("red", [2.6, 2.6])])
        self.assertIn("stop after", message.lower())


if __name__ == "__main__":
    unittest.main()
