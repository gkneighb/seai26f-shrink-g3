import sys
import json

import numpy as np

from ask1 import load, to_num
from ask4 import goal_cols, scores
from ask7 import choose, BUDGET

EPS = 0.01


def evaluate(path, subset=None):
    header, data = load(path)
    goals = goal_cols(header)
    rows, G = [], []
    for n, r in enumerate(data):
        if subset is not None and n not in subset:
            continue
        vals = [to_num(r[i]) if i < len(r) else None for i in goals]
        if goals and all(v is not None for v in vals):
            rows.append(n)
            G.append(vals)
    if not rows:
        return None
    s = scores(header, goals, G)
    sc = {n: float(v) for n, v in zip(rows, s)}

    res = choose(path, subset)
    labelled = res[0]
    seen = [n for n in labelled if n in sc]
    if seen:
        pick = min(seen, key=lambda n: (sc[n], n))
    else:
        pick = rows[0]
    p = sc[pick]
    best_row = min(rows, key=lambda n: (sc[n], n))
    b = sc[best_row]

    rng = np.random.RandomState(1)
    allv = np.array([sc[n] for n in rows])
    k = min(BUDGET, len(rows))
    draws = np.array([rng.choice(allv, k, replace=False).min() for _ in range(500)])
    q10, q50, q90 = np.quantile(draws, [0.1, 0.5, 0.9])

    def tie(x, y):
        if x == "picker" and y == "random" or x == "random" and y == "picker":
            return q10 <= p <= q90
        if "best" in (x, y) and "picker" in (x, y):
            return p - b <= EPS
        return q10 <= b + EPS

    val = {"best": b, "picker": p, "random": float(q50)}
    order = sorted(val, key=lambda t: (val[t], {"best": 0, "picker": 1, "random": 2}[t]))
    ranks = {}
    rank = 0
    rep = None
    for t in order:
        if rep is None:
            ranks[t] = 0
            rep = t
        elif tie(rep, t):
            ranks[t] = rank
        else:
            rank += 1
            ranks[t] = rank
            rep = t
    return pick, best_row, p, b, (q10, q50, q90), ranks, labelled


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    out = evaluate(path, subset)
    if out is None:
        print("No costed rows to compare.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    pick, best_row, p, b, (q10, q50, q90), ranks, labelled = out
    print("Score = combined normalised distance to ideal over effort, months, defects, risk (lower is better).")
    print(f"Picker looked at goals of {len(labelled)} rows and chose row {pick}: score {p:.4f}")
    print(f"Random: best of 12 random rows, over 500 draws: median {q50:.4f} (10%-90%: {q10:.4f}-{q90:.4f})")
    print(f"True best plan in the set: row {best_row}: score {b:.4f}")
    print(f"Ranks (0 best, ties shared): picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
