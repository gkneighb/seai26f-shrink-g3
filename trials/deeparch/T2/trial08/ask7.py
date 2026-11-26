import json
import math
import sys

from ask1 import load, to_num
from ask2 import goal_cols, feature_cols

N_LABEL = 10
N_SEED = 5
N_PICK = 12


def features(header, rows):
    goals = goal_cols(header)
    feats = feature_cols(header, goals)
    raw = [[to_num(r[c]) if c < len(r) else None for c in feats] for r in rows]
    nf = len(feats)
    means, stds = [], []
    for j in range(nf):
        col = [x[j] for x in raw if x[j] is not None]
        if col:
            m = sum(col) / len(col)
            s = math.sqrt(sum((a - m) ** 2 for a in col) / len(col)) or 1.0
        else:
            m, s = 0.0, 1.0
        means.append(m)
        stds.append(s)
    return [[((a if a is not None else means[j]) - means[j]) / stds[j]
             for j, a in enumerate(x)] for x in raw]


def dist(a, b):
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def run(header, rows):
    n = len(rows)
    goal = header.index("Aws-theano-")
    X = features(header, rows)
    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        r = rows[i]
        v = to_num(r[goal]) if goal < len(r) else None
        if v is not None:
            known[i] = v

    if n == 0:
        return [], []
    dim = len(X[0]) if X else 0
    cen = [sum(x[j] for x in X) / n for j in range(dim)]
    first = min(range(n), key=lambda i: dist(X[i], cen))
    look(first)
    while len(labelled) < min(N_SEED, n):
        best = max((i for i in range(n) if i not in labelled),
                   key=lambda i: min(dist(X[i], X[l]) for l in labelled))
        look(best)

    def predict(i, k=3):
        if not known:
            return 0.0, 1.0
        d = sorted((dist(X[i], X[l]), known[l]) for l in known)
        nb = d[:k]
        ws = [1.0 / (dd + 1e-6) for dd, _ in nb]
        return sum(w * y for w, (_, y) in zip(ws, nb)) / sum(ws), d[0][0]

    while len(labelled) < min(N_LABEL, n):
        vals = list(known.values())
        if len(vals) > 1:
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        else:
            sd = 1.0
        best, bs = None, None
        for i in range(n):
            if i in labelled:
                continue
            p, md = predict(i)
            s = p - 0.3 * sd * md
            if bs is None or s < bs:
                best, bs = i, s
        look(best)

    scored = []
    for i in range(n):
        if i in known:
            scored.append((known[i], i))
        elif i not in labelled:
            scored.append((predict(i)[0], i))
    scored.sort()
    picks = [i for _, i in scored[:N_PICK]]
    return labelled, picks, known


def main():
    header, rows = load(sys.argv[1])
    labelled, picks, known = run(header, rows)
    print(f"Looked at the bills of {len(labelled)} rows: {labelled}")
    if known:
        b = min(known, key=known.get)
        print(f"Cheapest seen so far: row {b}, bill {known[b]:.4g}")
    print("Recommended twelve runs (best first, "
          "known bills for looked-at rows, nearest-neighbour estimates otherwise):")
    print("  " + ", ".join(str(i) for i in picks))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
