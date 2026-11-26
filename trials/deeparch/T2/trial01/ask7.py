import sys
import json

from ask1 import load
from ask2 import num, build, vec, predict, GOAL


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, feats, cols = build(header, rows)
    X = [vec(r, feats, cols) for r in rows]
    n = len(rows)
    budget = 12
    labelled = []
    known = {}  # row -> bill (only for rows whose goal we looked at)

    def look(i):
        labelled.append(i)
        r = rows[i]
        y = num(r[gi]) if len(r) > gi else None
        if y is not None:
            known[i] = y

    if n == 0:
        print("No rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # diverse seeds via farthest-point sampling (features only)
    nseed = min(6, n, budget)
    zero = [0.0] * len(feats)
    first = min(range(n), key=lambda i: dist(X[i], zero))
    seeds = [first]
    mind = [dist(X[i], X[first]) for i in range(n)]
    while len(seeds) < nseed:
        nxt = max((i for i in range(n) if i not in seeds), key=lambda i: mind[i])
        seeds.append(nxt)
        for i in range(n):
            d = dist(X[i], X[nxt])
            if d < mind[i]:
                mind[i] = d
    for s in seeds:
        look(s)

    # exploit: label the row predicted cheapest
    while len(labelled) < min(budget, n):
        train = [(X[i], y) for i, y in known.items()]
        cand = [i for i in range(n) if i not in labelled]
        if not cand:
            break
        if train:
            k = min(3, len(train))
            best = min(cand, key=lambda i: predict(X[i], train, k=k))
        else:
            best = cand[0]
        look(best)

    train = [(X[i], y) for i, y in known.items()]
    score = {}
    for i in range(n):
        if i in known:
            score[i] = known[i]
        elif i in labelled:
            continue
        elif train:
            score[i] = predict(X[i], train, k=min(3, len(train)))
    picks = sorted(score, key=lambda i: score[i])[:12]

    print("Looked at the bill of %d runs: %s" % (len(labelled), labelled))
    print("Recommended twelve runs (best first):")
    for i in picks:
        tag = "actual" if i in known else "predicted"
        print("row %d: %s bill %.4g | %s" % (i, tag, score[i], ",".join(rows[i][:gi])))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
