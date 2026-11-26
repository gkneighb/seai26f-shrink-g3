import sys
import json

import numpy as np

from ask1 import load, to_num
from ask2 import GOALS, feature_names, build_matrix, has_known


def gini(p):
    return 2 * p * (1 - p)


def best_interval(x, y):
    n = len(x)
    base = gini(y.mean())
    uniq = np.unique(x)
    if len(uniq) > 25:
        cands = np.unique(np.quantile(x, np.linspace(0.05, 0.95, 37)))
    else:
        cands = uniq
    lo_all, hi_all = float(x.min()), float(x.max())
    best = None
    for t in cands:
        for kind in ("ge", "le"):
            m = x >= t if kind == "ge" else x <= t
            k = int(m.sum())
            if k < max(3, 0.01 * n) or k > n - 3:
                continue
            p1 = y[m].mean()
            p0 = y[~m].mean()
            gain = base - (k / n * gini(p1) + (n - k) / n * gini(p0))
            if best is None or gain > best[0]:
                lo, hi = (float(t), hi_all) if kind == "ge" else (lo_all, float(t))
                best = (gain, lo, hi, float(p1), float(p0), k)
    return best


def analyze(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    feats = feature_names(header)
    known = [i for i, r in enumerate(rows) if has_known(r, idx, goals)]
    if not known:
        return []
    X = build_matrix(header, [rows[i] for i in known], feats)
    y = np.array([1.0 if any(to_num(rows[i][idx[g]]) > 0 for g in goals) else 0.0
                  for i in known])
    if y.min() == y.max():
        return []
    out = []
    for j, f in enumerate(feats):
        x = X[:, j]
        if x.min() == x.max():
            continue
        b = best_interval(x, y)
        if b:
            out.append((b[0], f, b[1], b[2], b[3], b[4], b[5]))
    out.sort(key=lambda t: -t[0])
    return out, float(y.mean()), len(y)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    res = analyze(header, rows)
    factors = []
    if res:
        out, rate, n = res
        print(f"Smelly (Is_LM+ or Is_FE+) rate overall: {rate:.3f} over {n} labelled methods")
        print("Metrics that best separate smelly methods (by gini gain):")
        for gain, f, lo, hi, p1, p0, k in out[:6]:
            print(f"  {f} in [{lo:g}, {hi:g}]: smelly rate {p1:.3f} inside "
                  f"(n={k}) vs {p0:.3f} outside; gain={gain:.4f}")
            if lo == hi:
                factors.append({"column": f, "value": lo})
            else:
                factors.append({"column": f, "lo": lo, "hi": hi})
    else:
        print("Not enough labelled data to determine what makes methods smelly.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
