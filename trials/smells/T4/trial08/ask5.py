import sys
import json

import numpy as np

from ask1 import load
from ask2 import build, to_num


def gain(inside, y):
    n = len(y)
    k = int(inside.sum())
    if k == 0 or k == n:
        return 0.0

    def gini(v):
        p = v.mean()
        return 2 * p * (1 - p)

    return gini(y) - (k / n) * gini(y[inside]) - ((n - k) / n) * gini(y[~inside])


def best_interval(col, y):
    u = np.unique(col)
    if len(u) < 2:
        return None
    cuts = u if len(u) <= 25 else np.unique(np.quantile(col, np.linspace(0.02, 0.98, 25)))
    cands = []
    for t in cuts:
        cands.append((float(u[0]), float(t)))
        above = u[u > t]
        if len(above):
            cands.append((float(above[0]), float(u[-1])))
    if len(u) <= 12:
        for v in u:
            cands.append((float(v), float(v)))
    best = None
    for lo, hi in cands:
        ins = (col >= lo) & (col <= hi)
        g = gain(ins, y)
        if best is None or g > best[0]:
            best = (g, lo, hi)
    return best


def analyse(path):
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    X = np.asarray(X, float)
    keep, y = [], []
    for i, r in enumerate(rows):
        vals = [to_num(get(r, g)) for g in goals]
        if all(v is None for v in vals):
            continue
        keep.append(i)
        y.append(1.0 if any(v is not None and v > 0 for v in vals) else 0.0)
    if not keep or not feats:
        return []
    X = X[keep]
    y = np.asarray(y)
    base = float(y.mean())
    res = []
    for j, f in enumerate(feats):
        b = best_interval(X[:, j], y)
        if b is None or b[0] <= 0:
            continue
        g, lo, hi = b
        ins = (X[:, j] >= lo) & (X[:, j] <= hi)
        rate_in = float(y[ins].mean()) if ins.any() else 0.0
        rate_out = float(y[~ins].mean()) if (~ins).any() else 0.0
        res.append((g, f, lo, hi, rate_in, rate_out, int(ins.sum())))
    res.sort(key=lambda t: -t[0])
    return res, base, len(y)


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def main():
    out = analyse(sys.argv[1])
    factors = []
    if out:
        res, base, n = out
        print(f"Smelly = Is_LM+ or Is_FE+ set; {base:.1%} of {n} labelled methods.")
        print("Metric ranges that best separate smelly methods:")
        for g, f, lo, hi, ri, ro, k in res[:6]:
            print(f"  {f} in [{fmt(lo)}, {fmt(hi)}]: smell rate {ri:.2f} "
                  f"(n={k}) vs {ro:.2f} outside")
            if lo == hi:
                factors.append({"column": f, "value": fmt(lo)})
            else:
                factors.append({"column": f, "lo": fmt(lo), "hi": fmt(hi)})
    else:
        print("No informative metrics found.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
