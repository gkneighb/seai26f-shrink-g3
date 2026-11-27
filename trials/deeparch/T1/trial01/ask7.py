import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def build_features(header, rows, gi):
    cols = [i for i, h in enumerate(header)
            if i != gi and not h.endswith("X")]
    data = []
    for c in cols:
        vals = [num(r[c]) if c < len(r) else None for r in rows]
        known = sorted(v for v in vals if v is not None)
        med = known[len(known) // 2] if known else 0.0
        vals = [med if v is None else v for v in vals]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        data.append([(v - lo) / span for v in vals])
    return [[data[j][i] for j in range(len(cols))] for i in range(len(rows))]


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def predict(X, labelled, y, i, k=4):
    ds = sorted((dist(X[i], X[j]), j) for j in labelled)[:k]
    w = [1.0 / (d + 0.05) for d, _ in ds]
    return sum(wi * y[j] for wi, (_, j) in zip(w, ds)) / sum(w)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = len(header) - 1
    n = len(rows)
    X = build_features(header, rows, gi)

    y = {}
    looked = []

    def look(i):
        if i in y or len(looked) >= 12:
            return
        looked.append(i)
        v = num(rows[i][gi]) if gi < len(rows[i]) else None
        y[i] = v if v is not None else float("inf")

    if n == 0:
        print("No data.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # initial: farthest-point sampling, starting near centroid
    dim = len(X[0])
    cen = [sum(x[d] for x in X) / n for d in range(dim)]
    first = min(range(n), key=lambda i: dist(X[i], cen))
    look(first)
    init = min(6, n)
    while len(looked) < init:
        best = max((i for i in range(n) if i not in y),
                   key=lambda i: min(dist(X[i], X[j]) for j in looked))
        look(best)

    # adaptive: exploit with small exploration bonus
    while len(looked) < min(12, n):
        fin = [j for j in looked if math.isfinite(y[j])]
        if not fin:
            break
        vals = [y[j] for j in fin]
        sd = (max(vals) - min(vals)) or 1.0
        best, bs = None, None
        for i in range(n):
            if i in y:
                continue
            p = predict(X, fin, y, i)
            md = min(dist(X[i], X[j]) for j in looked)
            s = p - 0.3 * sd * md
            if bs is None or s < bs:
                best, bs = i, s
        if best is None:
            break
        look(best)

    fin = [j for j in looked if math.isfinite(y[j])]
    scored = [(y[j], j) for j in fin]
    for i in range(n):
        if i not in y and fin:
            scored.append((predict(X, fin, y, i), i))
    scored.sort()
    picks = [i for _, i in scored[:12]]

    print("Looked at goals of %d rows: %s" % (len(looked), looked))
    best_known = min(fin, key=lambda j: y[j]) if fin else None
    if best_known is not None:
        print("Cheapest bill seen so far: row %d at %.4g" % (best_known, y[best_known]))
    print("Recommended twelve runs (best first):")
    for i in picks:
        tag = "measured" if i in y else "predicted"
        v = y[i] if i in y else predict(X, fin, y, i)
        print("  row %d  %s bill %.4g" % (i, tag, v))
    print("RESULT " + json.dumps({"labelled": looked, "picks": picks}))


if __name__ == "__main__":
    main()
