import sys, json
import numpy as np
from ask1 import load, goal_indices
from ask7 import choose, look, zscores, score_of


def evaluate(path, trials=200):
    header, rows = load(path)
    gi = goal_indices(header)
    known = {}
    for n in range(len(rows)):
        g = look(rows, gi, n)
        if g is not None:
            known[n] = g
    mu, sd = zscores(known)
    true = {n: score_of(v, mu, sd) for n, v in known.items()}

    labelled, picks, _ = choose(path)
    seen = [n for n in labelled if n in true]
    pick = min(seen, key=lambda n: true[n]) if seen else picks[0]
    picker_score = true.get(pick, float("inf"))

    rng = np.random.RandomState(1)
    ids = sorted(true)
    k = min(12, len(ids))
    bests = []
    first = None
    for t in range(trials):
        s = rng.choice(ids, size=k, replace=False)
        if first is None:
            first = [int(x) for x in s]
        bests.append(min(true[int(x)] for x in s))
    random_score = float(np.median(bests))
    best_row = min(true, key=lambda n: true[n])
    best_score = true[best_row]

    span = (max(true.values()) - min(true.values())) or 1.0
    eps = 0.02 * span
    vals = {"picker": picker_score, "random": random_score, "best": best_score}
    order = sorted(vals, key=lambda m: vals[m])
    ranks = {}
    r = 0
    ref = None
    for m in order:
        if ref is None:
            ref = vals[m]
        elif vals[m] - ref > eps:
            r += 1
            ref = vals[m]
        ranks[m] = r
    return pick, vals, ranks, best_row, labelled, first, len(ids)


def main():
    path = sys.argv[1]
    pick, vals, ranks, best_row, labelled, first, n = evaluate(path)
    print(f"Compared on a combined goal score (mean z-score of log effort, months, defects, risks; "
          f"lower is better) over {n} plans with known goals.")
    print(f"Picker looked at {len(labelled)} rows and chose row {pick}: score={vals['picker']:.3f}")
    print(f"Random: best of 12 random rows, median over many draws: score={vals['random']:.3f}")
    print(f"True best row {best_row}: score={vals['best']:.3f}")
    print("Rank (0 is best, ties share a rank): " +
          ", ".join(f"{k}={v}" for k, v in ranks.items()))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
