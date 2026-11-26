import sys
import json

from ask1 import load, to_num
from ask2 import feature_stats, vec, predict

GOAL = "Aws-theano-"
BUDGET = 12
INIT = 6


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def run(path):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    n = len(rows)
    if n == 0:
        print("No rows.")
        print('RESULT {"labelled": [], "picks": []}')
        return
    stats = feature_stats(rows, feats, list(range(n)))
    vs = [vec(r, stats) for r in rows]

    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        g = to_num(rows[i][gi]) if gi < len(rows[i]) else None
        if g is not None:
            known[i] = g

    # diverse start: farthest-point sampling from the row nearest the centroid
    dim = len(vs[0]) if vs else 0
    cen = [sum(v[d] for v in vs) / n for d in range(dim)]
    first = min(range(n), key=lambda i: dist(vs[i], cen))
    look(first)
    while len(labelled) < min(INIT, n):
        best = max((i for i in range(n) if i not in labelled),
                   key=lambda i: min(dist(vs[i], vs[j]) for j in labelled))
        look(best)

    # exploit: label the row predicted cheapest
    while len(labelled) < min(BUDGET, n):
        if not known:
            break
        ids = list(known)
        tv = [vs[j] for j in ids]
        ys = [known[j] for j in ids]
        k = min(3, len(ids))
        cand = [i for i in range(n) if i not in labelled]
        if not cand:
            break
        nxt = min(cand, key=lambda i: predict(tv, ys, vs[i], k=k))
        look(nxt)

    ids = list(known)
    tv = [vs[j] for j in ids]
    ys = [known[j] for j in ids]
    k = min(3, len(ids)) if ids else 0
    score = {}
    for i in range(n):
        if i in known:
            score[i] = known[i]
        elif ids:
            score[i] = predict(tv, ys, vs[i], k=k)
        else:
            score[i] = float("inf")
    picks = sorted(range(n), key=lambda i: score[i])[:BUDGET]

    print(f"Looked at the bills of {len(labelled)} rows; modelled the rest by nearest similar configs.")
    print("Recommended runs (cheapest expected first):")
    for i in picks:
        tag = "actual" if i in known else "predicted"
        print(f"  row {i}: bill {score[i]:.4g} ({tag})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv>")
        return
    run(sys.argv[1])


if __name__ == "__main__":
    main()
