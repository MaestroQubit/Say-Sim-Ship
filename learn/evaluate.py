"""Test the trained driving model in random rooms it has never seen."""

import argparse
from pathlib import Path

import numpy as np

from core.policy import Policy
from learn.train import rollout_population
from sim.env import random_scenario

ROOT = Path(__file__).resolve().parents[1]


def main(path=ROOT / "models" / "nav_policy.npz", n=300, seed=999):
    p = Policy.load(path)
    print(f"{'obstacles':>10} | {'sim mode':<28} | success | crash | gave up")
    for max_obs in (0, 3, 5):
        for randomize, name in (
            (False, "perfect robot"),
            (True, "messy robot (real-life-like)"),
        ):
            rng = np.random.default_rng(seed)
            rooms = [random_scenario(rng, max_obstacles=max_obs) for _ in range(n)]
            _, s, c = rollout_population(p, p.theta[None], rooms, rng, randomize)
            s, c = s.mean(), c.mean()
            print(
                f"{'up to ' + str(max_obs):>10} | {name:<28} | {s:6.1%} | {c:5.1%} | {max(0.0, 1 - s - c):6.1%}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained navigation policy.")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "nav_policy.npz")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=999)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be a positive integer.")
    main(args.model, n=args.count, seed=args.seed)
