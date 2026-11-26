import sys
import json
import math

from ask1 import load
from ask2 import feature_matrix, build_model, normalize, predict, to_float, GOAL

BUDGET = 12
INIT = 4


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    if n == 0:
        print("No rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    gi = header.index(GOAL)
    _, raw = feature_matrix(header, rows)
    means, stds = build_model(raw, list(range(n)))
    X = [normalize(r, means, stds) for r in raw]

    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        r = rows[i]
        v = to_float(r[gi]) if gi < len(r) else None
        if v is not None:
            known[i] = v

    # initial: spread-out rows (farthest-point), starting near the centre
    first = min(range(n), key=lambda i: sum(a * a for a in X[i]))
    look(first)
    while len(labelled) < min(INIT, n):
        best = max((i for i in range(n) if i not in labelled),
                   key=lambda i: min(dist(X[i], X[j]) for j in labelled))
        look(best)

    # adaptive: low predicted bill, with a bonus for being far from what we know
    while len(labelled) < min(BUDGET, n):
        cand = [i for i in range(n) if i not in labelled]
        if not known:
            i = max(cand, key=lambda i: min(dist(X[i], X[j]) for j in labelled))
            look(i)
            continue
        ys = list(known.values())
        m = sum(ys) / len(ys)
        sd = math.sqrt(sum((y - m) ** 2 for y in ys) / len(ys)) or 1.0
        train = [(X[j], y) for j, y in known.items()]
        k = min(3, len(train))
        bestc, bests = None, None
        for i in cand:
            p = predict(X[i], train, k=k)
            d = min(dist(X[i], X[j]) for j in labelled)
            score = p - 0.3 * sd * d
            if bests is None or score < bests:
                bests, bestc = score, i
        look(bestc)

    # final ranking: actual bill if seen, else predicted
    est = {}
    train = [(X[j], y) for j, y in known.items()]
    for i in range(n):
        if i in known:
            est[i] = known[i]
        elif train:
            est[i] = predict(X[i], train, k=min(3, len(train)))
        else:
            est[i] = 0.0
    picks = sorted(range(n), key=lambda i: (est[i], i))[:min(BUDGET, n)]

    print("Looked at the bills of %d rows: %s" % (len(labelled), labelled))
    print("Recommended runs (best first), with actual or predicted bill:")
    for i in picks:
        print("  row %d: %.4f (%s)" % (i, est[i], "actual" if i in known else "predicted"))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
