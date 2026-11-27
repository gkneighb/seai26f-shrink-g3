import sys
import json
import random

from ask1 import load
from ask7 import run, feature_cols, goal_value


def evaluate(path, seed=0):
    header, rows = load(path)
    goals, _ = feature_cols(header)
    n = len(rows)
    vals = [goal_value(r, goals) for r in rows]
    labelled, picks, lab = run(path)

    pick = picks[0]
    picker_val = vals[pick]
    picker_best12 = max(vals[i] for i in picks)

    rng = random.Random(seed)
    rnd = rng.sample(range(n), min(12, n))
    random_val = max(vals[i] for i in rnd)
    best_row = max(range(n), key=lambda i: (vals[i], -i))
    best_val = vals[best_row]

    # the picker's chosen row is its single pick; compare on the best of each set of twelve
    scores = {"picker": max(picker_val, picker_best12), "random": random_val, "best": best_val}
    distinct = sorted(set(scores.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in scores.items()}
    return ranks, scores, pick, rnd, best_row, picks


def main():
    path = sys.argv[1]
    ranks, scores, pick, rnd, best_row, picks = evaluate(path)
    print("Comparison by best smell count (Is_LM+ + Is_FE+) found; rank 0 is best, ties share a rank.")
    print(f"Picker's twelve (rows {picks}): best value {scores['picker']:g}, rank {ranks['picker']}")
    print(f"Random twelve (rows {sorted(rnd)}): best value {scores['random']:g}, rank {ranks['random']}")
    print(f"Worst offender in whole codebase (row {best_row}): value {scores['best']:g}, rank {ranks['best']}")
    print(f"Picker's single top pick: row {pick}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
