"""Shared settings. The SAME numbers are used by the simulator and the real robot,
so a model trained in the sim sees the same kind of inputs on hardware.

All distances are in metres, angles in radians, time in seconds.
"""

import numpy as np

ARENA_SIZE = 4.0


ROBOT_RADIUS = 0.10
WHEELBASE = 0.16
MAX_WHEEL_SPEED = 0.40


DT = 0.1
MAX_STEPS = 300
GOAL_TOLERANCE = 0.15
SUCCESS_TOLERANCE = 0.30


RAY_ANGLES = np.deg2rad([-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0])
RAY_MAX = 1.5


OBS_SIZE = len(RAY_ANGLES) + 5
HIDDEN = (32, 32)
ACT_SIZE = 2
