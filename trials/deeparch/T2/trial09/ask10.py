import sys
import json
import random

from ask1 import load, to_num
from ask2 import feature_stats, vec, predict
from ask7 import dist, BUDGET, INIT

GOAL = "Aws-theano-"


def choose(rows, vs, gi):
    """Picker: looks at goals of at most BUDGET rows; returns (labelled, known)."""
    n = len(rows)
    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        g = to_num(rows[i][gi]) if gi < len(rows[i]) else None
        if g is not None:
            known[i] = g

    dim = len(vs[0]) if vs else 0
    cen = [sum(v[d] for v in vs) / n for d in range(dim)]
    look(min(range(n), key=lambda i: dist(vs[i], cen)))
    while len(labelled) < min(INIT, n):
        look(max((i for i in range(n) if i not in labelled),
                 key=lambda i: min(dist(vs[i], vs[j]) for j in labelled)))
    while len(labelled) < min(BUDGET, n) and known:
        ids = list(known)
        tv = [vs[j] for j in ids]
        ys = [known[j] for j in ids]
        k = min(3, len(ids))
        cand = [i for i in range(n) if i not in labelled]
        if not cand:
            break
        look(min(cand, key=lambda i: predict(tv, ys, vs[i], k=k)))
    return labelled, known


def ranks_of(vals):
    out = {}
    for name, v in vals.items():
        out[name] = len({w for w in vals.values()
                         if w < v - 1e-9 * max(1.0, abs(v))})
    return out


def run(path):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    n = len(rows)
    allknown = {}
    for i, r in enumerate(rows):
        g = to_num(r[gi]) if gi < len(r) else None
        if g is not None:
            allknown[i] = g
    if not allknown:
        print("No known bills.")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}')
        return
    stats = feature_stats(rows, feats, list(range(n)))
    vs = [vec(r, stats) for r in rows]
    labelled, known = choose(rows, vs, gi)
    if known:
        pick = min(known, key=lambda i: known[i])
    else:
        pick = labelled[0]
    pick_bill = known.get(pick, float("inf"))

    rng = random.Random(12345)
    rnd = rng.sample(range(n), min(12, n))
    rk = [allknown[i] for i in rnd if i in allknown]
    rand_bill = min(rk) if rk else float("inf")
    best_row = min(allknown, key=lambda i: allknown[i])
    best_bill = allknown[best_row]

    print(f"Picker looked at {len(labelled)} rows and chose row {pick} (bill {pick_bill:.4g}).")
    print(f"Best of 12 random rows: bill {rand_bill:.4g} (rows {sorted(rnd)}).")
    print(f"Cheapest config in the data: row {best_row}, bill {best_bill:.4g}.")
    r = ranks_of({"picker": pick_bill, "random": rand_bill, "best": best_bill})
    print(f"Ranks (0 is best): {r}")
    print("RESULT " + json.dumps({"ranks": r, "pick": pick}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    run(sys.argv[1])


if __name__ == "__main__":
    main()
