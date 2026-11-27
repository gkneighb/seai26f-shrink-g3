import sys
import json
import numpy as np

from ask1 import load
from ask2 import to_float
from ask4 import heuristic


def goal_values(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    vals = []
    for r in rows:
        v = [to_float(r[i]) if i < len(r) else float("nan") for i in goals]
        v = [x for x in v if x == x]
        vals.append(float(sum(v)) if v else float("nan"))
    return np.array(vals)


def dense_ranks(values):
    distinct = sorted(set(values), reverse=True)
    return [distinct.index(v) for v in values]


def compare(header, rows, k=12, seed=0):
    H = heuristic(header, rows)
    G = goal_values(header, rows)
    n = len(rows)
    order = sorted(range(n), key=lambda i: (-H[i], i))
    picks = order[:k]

    def best_of(idxs):
        known = [i for i in idxs if G[i] == G[i]]
        if not known:
            return None, 0.0
        b = max(known, key=lambda i: (G[i], -idxs.index(i)))
        return b, float(G[b])

    pick, pv = best_of(picks)
    rng = np.random.RandomState(seed)
    rand_idx = [int(i) for i in rng.choice(n, size=min(k, n), replace=False)]
    rb, rv = best_of(rand_idx)

    allknown = [i for i in range(n) if G[i] == G[i]]
    if allknown:
        bi = max(allknown, key=lambda i: (G[i], -i))
        bv = float(G[bi])
    else:
        bi, bv = None, 0.0

    # expected random result over many draws
    sims = []
    for s in range(200):
        r = np.random.RandomState(1000 + s)
        idx = [int(i) for i in r.choice(n, size=min(k, n), replace=False)]
        sims.append(best_of(idx)[1])
    exp_rand = float(np.mean(sims)) if sims else 0.0

    ranks = dense_ranks([pv, rv, bv])
    return {
        "pick": pick, "pv": pv, "rand_idx": rand_idx, "rb": rb, "rv": rv,
        "bi": bi, "bv": bv, "exp_rand": exp_rand, "picks": picks,
        "ranks": {"picker": ranks[0], "random": ranks[1], "best": ranks[2]},
    }


def main():
    header, rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    r = compare(header, rows)
    print(f"Picker (top 12 by complexity heuristic, then goals checked on those 12 only): "
          f"chose row {r['pick']} with smell count {r['pv']:g}")
    print(f"Random 12 rows (best of them): row {r['rb']} with smell count {r['rv']:g}; "
          f"average over 200 random draws: {r['exp_rand']:.2f}")
    print(f"Best in whole codebase: row {r['bi']} with smell count {r['bv']:g}")
    rk = r["ranks"]
    print(f"Ranks (0 is best, ties share): picker={rk['picker']}, random={rk['random']}, best={rk['best']}")
    print("RESULT " + json.dumps({"ranks": rk, "pick": r["pick"]}))


if __name__ == "__main__":
    main()
