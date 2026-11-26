import sys
import json

import numpy as np

from ask1 import load
from ask2 import build


def gini(p):
    return 2 * p * (1 - p)


def gain(mask, s):
    n = len(s)
    k = mask.sum()
    if k == 0 or k == n:
        return 0.0
    return gini(s.mean()) - (k / n * gini(s[mask].mean())
                             + (n - k) / n * gini(s[~mask].mean()))


def num(v):
    v = float(v)
    return int(v) if v == int(v) else v


def best_for_feature(x, s):
    ok = ~np.isnan(x)
    x, s = x[ok], s[ok]
    if len(x) < 4:
        return None
    u = np.unique(x)
    if len(u) < 2:
        return None
    best = None
    if len(u) <= 5:
        for v in u:
            g = gain(x == v, s)
            if best is None or g > best[0]:
                best = (g, {"value": num(v)}, s[x == v].mean())
        return best
    cands = np.unique(np.quantile(x, np.linspace(0.05, 0.95, 40)))
    for t in cands:
        left = x <= t
        g = gain(left, s)
        if g <= 0:
            continue
        if s[left].mean() >= s[~left].mean():
            rng = {"lo": num(x.min()), "hi": num(t)}
            rate = s[left].mean()
        else:
            above = u[u > t]
            if len(above) == 0:
                continue
            rng = {"lo": num(above[0]), "hi": num(x.max())}
            rate = s[~left].mean()
        if best is None or g > best[0]:
            best = (g, rng, rate)
    return best


def factors(header, rows, top=6):
    goals, feats, X, Y = build(header, rows)
    n = len(rows)
    s = np.array([1.0 if any((Y[g][i] or 0) > 0 for g in goals) else 0.0
                  for i in range(n)])
    res = []
    for j, f in enumerate(feats):
        b = best_for_feature(X[:, j], s)
        if b is None or b[0] <= 0:
            continue
        res.append((b[0], f, b[1], b[2]))
    res.sort(key=lambda t: -t[0])
    return s, res[:top]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    s, res = factors(header, rows)
    print("Smelly methods (LM+ or FE+): %d of %d (%.1f%%)"
          % (int(s.sum()), len(s), 100 * s.mean() if len(s) else 0))
    print("Metrics that best separate smelly methods:")
    out = []
    for g, f, cond, rate in res:
        if "value" in cond:
            d = "%s == %s" % (f, cond["value"])
        else:
            d = "%s in [%s, %s]" % (f, cond["lo"], cond["hi"])
        print("  %s -> smelly rate %.2f (gain %.4f)" % (d, rate, g))
        e = {"column": f}
        e.update(cond)
        out.append(e)
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
