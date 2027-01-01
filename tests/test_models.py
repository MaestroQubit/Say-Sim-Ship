import unittest
from pathlib import Path

import numpy as np

from core import config as C
from core.policy import Policy
from nlp.intent_model import IntentModel

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def test_policy_rejects_mismatched_observation_shape(self):
        policy = Policy()
        with self.assertRaises(ValueError):
            policy.act(np.zeros((1, C.OBS_SIZE - 1)))

    def test_intent_model_handles_negated_exploration_command(self):
        model = IntentModel.load(ROOT / "models" / "intent_model.npz")
        self.assertEqual(model.parse("don't go anywhere")["intent"], "STOP")
        self.assertEqual(model.metadata["held_out_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
