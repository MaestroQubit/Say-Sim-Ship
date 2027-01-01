"""Train the command model.   Run:  python -m nlp.train_intent   (a few seconds)"""

import argparse
from pathlib import Path

import numpy as np

from nlp.dataset import HELD_OUT, generate, generate_split
from nlp.intent_model import IntentModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "intent_model.npz"


def main(out=OUT):
    train, test = generate_split()
    print(f"{len(train)} training sentences, {len(test)} test sentences")
    validation_model = IntentModel().fit([t for t, _ in train], [l for _, l in train])

    pred = [validation_model.parse(t)["intent"] for t, _ in test]
    acc = np.mean([p == l for p, (_, l) in zip(pred, test)])
    print(f"accuracy on template-held-out validation sentences: {acc:.1%}")

    print("\nhand-written validation sentences:")
    right = 0
    for text, label in HELD_OUT:
        r = validation_model.parse(text)
        ok = r["intent"] == label
        right += ok
        print(
            f"  {'OK ' if ok else 'XX '} {text!r:55} -> {r['intent']:12} {r['colors']} ({r['confidence']:.2f})"
        )
    print(f"template-split held-out accuracy: {right}/{len(HELD_OUT)}")

    data = generate()
    model = IntentModel().fit([text for text, _ in data], [label for _, label in data])
    final_right = sum(model.parse(text)["intent"] == label for text, label in HELD_OUT)
    print(f"final model hand-written accuracy: {final_right}/{len(HELD_OUT)}")
    saved_path = model.save(
        out,
        metadata={
            "dataset_seed": 0,
            "examples_per_intent": 600,
            "template_held_out_accuracy": float(acc),
            "held_out_count": len(HELD_OUT),
            "held_out_accuracy": final_right / len(HELD_OUT),
        },
    )
    print(f"saved to {saved_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the command understanding model.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.out)
