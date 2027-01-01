import unittest

import numpy as np

from brain.planner import load_arena
from hardware.drivers import MockHardware


class MockHardwareTests(unittest.TestCase):
    def test_wheel_commands_do_not_reset_simulation_step_count(self):
        hardware = MockHardware(load_arena(), seed=4)
        hardware.set_goal(np.array([2.0, 2.0]))
        for _ in range(8):
            hardware.set_wheels(0.2, 0.2)
        self.assertEqual(hardware.env.steps, 8)


if __name__ == "__main__":
    unittest.main()
