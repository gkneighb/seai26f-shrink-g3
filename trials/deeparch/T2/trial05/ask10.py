import sys
import json
import random
from ask1 import load, to_num
from ask7 import run

GOAL = "Aws-theano-"


def ranks_of(vals, tol=1e-9):
    order = sorted(vals.items(), key=lambda kv: kv[1])
    out = {}
    rank = -1
    prev = None
    for k, v in order:
        if prev is None or abs(v - prev) > tol * max(1.0, abs(prev)):
            rank += 1
            prev = v
        out[k] = rank
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    goals = {}
    for i, r in enumerate(rows):
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            goals[i] = v
    if not goals:
        print("No bills available")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return

    _, picks = run(path, budget=12, picks_n=12)
    pick = picks[0] if picks else min(goals, key=goals.get)
    pick_val = goals.get(pick, float("inf"))

    rng = random.Random(0)
    sample = rng.sample(range(len(rows)), min(12, len(rows)))
    rand_vals = [goals[i] for i in sample if i in goals]
    rand_val = min(rand_vals) if rand_vals else float("inf")

    best_row = min(goals, key=goals.get)
    best_val = goals[best_row]

    print("Picker (12 looks) chose row %d: bill %.4f" % (pick, pick_val))
    print("Best of 12 random rows: bill %.4f" % rand_val)
    print("Cheapest ever seen: row %d bill %.4f" % (best_row, best_val))

    vals = {"picker": pick_val, "random": rand_val, "best": best_val}
    big = 1e300
    vals = {k: (v if v != float("inf") else big) for k, v in vals.items()}
    rk = ranks_of(vals)
    print("RESULT " + json.dumps({"ranks": rk, "pick": pick}))


if __name__ == "__main__":
    main()
