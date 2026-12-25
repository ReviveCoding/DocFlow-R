"""Score one DocFlow-R field with the frozen predicted-net-benefit router."""
import argparse
import json
import math
from pathlib import Path
import struct


def linear(model, x):
    return model["bias"] + sum(a * b for a, b in zip(model["coef"], x, strict=True))


def boosted(model, x):
    total = model["base"]
    for tree in model["trees"]:
        i = 0
        while tree["left"][i] != -1:
            side = "left" if x[tree["split"][i]] <= tree["threshold"][i] else "right"
            i = tree[side][i]
        total += model["rate"] * tree["leaf"][i]
    return total


def score(spec, x):
    if len(x) != len(spec["fields"]) + 14 or not all(math.isfinite(y) for y in x):
        raise ValueError("feature dimension or value outside the router contract")
    z = linear(spec["cal"], [linear(spec["risk"], x)])
    probability = 1 / (1 + math.exp(-min(30, max(-30, z))))
    # scikit-learn routes tree inputs in float32. The linear terms retain float64.
    f32 = [struct.unpack("f", struct.pack("f", v))[0] for v in x]
    gains = [boosted(spec[k][0], f32) + linear(spec[k][1], x) for k in ("crop", "review")]
    return [probability, *gains]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--corpus", choices=["registration-form", "ad-buy-form"], default="ad-buy-form")
    parser.add_argument("--seed", type=int, choices=[17, 41, 73], default=17)
    parser.add_argument("--features", type=Path, help="JSON array from r3/src/policy.py feature()")
    args = parser.parse_args()
    spec = json.loads((args.weights / f"{args.corpus}-{args.seed}.json").read_bytes())
    row = json.loads(args.features.read_bytes()) if args.features else [0.0] * 14 + [1.0] + [0.0] * (len(spec["fields"]) - 1)
    names = ("calibrated_error_risk", "crop_gain", "review_gain")
    print(json.dumps(dict(zip(names, score(spec, row))), allow_nan=False))
