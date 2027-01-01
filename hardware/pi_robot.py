"""The program that runs ON the real robot (Raspberry Pi).

It uses the exact same trained model files as the simulator: models/nav_policy.npz
and models/intent_model.npz. Nothing is re-written for hardware - the model is
simply copied onto the robot.

On the Pi:     python -m hardware.pi_robot
On a laptop:   python -m hardware.pi_robot --mock      (fake hardware, for testing)
One command:   python -m hardware.pi_robot --mock "go to the red box"
"""

# Direct script entry points add the repo root before local package imports.
# ruff: noqa: E402
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.pathfinder import find_route
from brain.planner import load_arena, plan_text
from core import config as C
from core.obs import make_observation
from core.odometry import Odometry
from core.policy import Policy
from core.safety import safety_filter
from nlp.intent_model import IntentModel

SAFETY_DISTANCE = 0.06


def drive_to(hw, odo, policy, goal, label):
    goal = np.array([goal], float)
    if hasattr(hw, "set_goal"):
        hw.set_goal(goal[0])
    for _ in range(C.MAX_STEPS):
        rays = hw.read_rays()
        speeds, gyro, dt = hw.read_motion()
        pose = odo.update(speeds, gyro, dt)
        if np.hypot(*(goal[0] - pose[:2])) < C.GOAL_TOLERANCE:
            hw.stop()
            return "reached"
        if rays[len(rays) // 2] < SAFETY_DISTANCE:
            hw.stop()
            return "blocked (safety stop)"
        obs = make_observation(rays[None], pose[None], goal, speeds[None])
        left, right = safety_filter(rays[None], policy.act(obs))[0]
        hw.set_wheels(left, right)
        if getattr(hw, "crashed", lambda: False)():
            hw.stop()
            return "crashed"
    hw.stop()
    return "timed out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?")
    ap.add_argument(
        "--mock", action="store_true", help="use the simulator instead of real parts"
    )
    a = ap.parse_args()

    arena = load_arena(ROOT / "arena.json")
    policy = Policy.load(ROOT / "models" / "nav_policy.npz")
    nlu = IntentModel.load(ROOT / "models" / "intent_model.npz")
    if a.mock:
        from hardware.drivers import MockHardware

        hw = MockHardware(arena)
    else:
        from hardware.drivers import RealHardware

        hw = RealHardware()
    odo = Odometry(*arena["home"])
    print("Robot ready. Put it on the home square facing right (+x).")

    def handle(text):
        parsed, goals, msg = plan_text(nlu, text, arena)
        print(f"understood {parsed['intent']} {parsed['colors']} -> {msg}")
        for label, xy in goals:
            route = find_route(arena, odo.pose[0, :2], xy)
            if not route:
                r = "unreachable (no safe route)"
                break
            for wp in route:
                r = drive_to(hw, odo, policy, wp, label)
                if r != "reached":
                    break
            extra = ""
            if a.mock:
                err = np.hypot(*(hw.true_pose()[:2] - odo.pose[0, :2]))
                extra = f"  (odometry error {err * 100:.0f} cm)"
            print(f"   {label}: {r}{extra}")
            if r != "reached":
                break
        hw.stop()

    try:
        if a.command:
            handle(a.command)
        else:
            while True:
                text = input("> ").strip()
                if text in {"quit", "exit", "q"}:
                    break
                if text:
                    handle(text)
    finally:
        hw.stop()
        if hasattr(hw, "close"):
            hw.close()


if __name__ == "__main__":
    main()
