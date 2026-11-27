import sys
import json
import math

from ask1 import load, goal_columns, to_num
from ask2 import input_columns, cell

BUDGET = 12
LABEL = 8


def build(path):
    header, rows = load(path)
    goals = goal_columns(header)
    ins = input_columns(header, goals)
    lo, hi = {}, {}
    for i, isnum in ins:
        if isnum:
            vs = [to_num(cell(r, i)) for r in rows]
            vs = [v for v in vs if v is not None]
            if vs:
                lo[i], hi[i] = min(vs), max(vs)
    X = []
    for r in rows:
        x = []
        for i, isnum in ins:
            c = cell(r, i)
            if c in ("?", ""):
                x.append(None)
            elif isnum:
                x.append(to_num(c))
            else:
                x.append(c)
        X.append(x)

    def dist(a, b):
        d = 0.0
        for j, (i, isnum) in enumerate(ins):
            x, y = X[a][j], X[b][j]
            if x is None or y is None:
                d += 1.0
            elif isnum:
                span = hi.get(i, 0) - lo.get(i, 0)
                d += ((x - y) / span) ** 2 if span else 0.0
            else:
                d += 0.0 if x == y else 1.0
        return math.sqrt(d / max(1, len(ins)))

    return header, rows, goals, dist


def look(rows, goals, idx):
    return [to_num(cell(rows[idx], i)) for i, _, _ in goals]


def score_all(labels, goals):
    ok = {k: v for k, v in labels.items() if None not in v}
    sc = {}
    if not ok:
        return {k: 1.0 for k in labels}
    ng = len(goals)
    lo = [min(v[m] for v in ok.values()) for m in range(ng)]
    hi = [max(v[m] for v in ok.values()) for m in range(ng)]
    for k, v in labels.items():
        if None in v:
            sc[k] = 1.0
            continue
        s = 0.0
        for m, (_, _, sign) in enumerate(goals):
            span = hi[m] - lo[m]
            n = (v[m] - lo[m]) / span if span else 0.0
            if sign > 0:
                n = 1 - n
            s += n * n
        sc[k] = math.sqrt(s / ng)
    return sc


def predict(idx, sc, dist, k=3):
    ds = sorted((dist(idx, j), j) for j in sc)
    near = ds[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in near]
    p = sum(w * sc[j] for w, (_, j) in zip(ws, near)) / sum(ws)
    return p, ds[0][0]


def choose(path):
    header, rows, goals, dist = build(path)
    n = len(rows)
    if n == 0:
        return [], [], {}
    labels = {}
    # start: medoid of a sample
    step = max(1, n // 150)
    samp = list(range(0, n, step))
    start = min(samp, key=lambda a: sum(dist(a, b) for b in samp))
    labels[start] = look(rows, goals, start)
    # farthest-first for diversity
    while len(labels) < min(4, n):
        c = max((i for i in range(n) if i not in labels),
                key=lambda i: min(dist(i, j) for j in labels))
        labels[c] = look(rows, goals, c)
    # exploit with exploration bonus
    while len(labels) < min(LABEL, n):
        sc = score_all(labels, goals)
        best, bv = None, None
        for i in range(n):
            if i in labels:
                continue
            p, md = predict(i, sc, dist)
            v = p - 0.5 * md
            if bv is None or v < bv:
                best, bv = i, v
        labels[best] = look(rows, goals, best)
    sc = score_all(labels, goals)
    allsc = dict((i, (s, True)) for i, s in sc.items())
    cands = []
    for i in range(n):
        if i not in labels:
            p, _ = predict(i, sc, dist)
            cands.append((p, i))
    cands.sort()
    for p, i in cands[:max(0, BUDGET - len(labels))]:
        allsc[i] = (p, False)
    picks = sorted(allsc, key=lambda i: (allsc[i][0], i))[:BUDGET]
    return list(labels), picks, allsc


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    labelled, picks, allsc = choose(sys.argv[1])
    print("Recommended %d plans to send for full review (best first)." % len(picks))
    print("Goals were looked at for only %d plans; the rest are predicted from" % len(labelled))
    print("their similarity to those plans.")
    print("row\tscore\tbasis")
    for i in picks:
        s, real = allsc[i]
        print("%d\t%.4f\t%s" % (i, s, "looked at" if real else "predicted"))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
