import sys
import json

from ask1 import load, to_float
from ask2 import build


def best_range(x, y):
    import numpy as np
    ok = ~np.isnan(x)
    x = x[ok]
    y = y[ok]
    if len(x) == 0 or x.min() == x.max():
        return None
    base = y.mean()
    uniq = np.unique(x)
    if len(uniq) > 30:
        cands = np.unique(np.quantile(x, np.linspace(0, 1, 31)))
    else:
        cands = uniq
    n = len(x)

    def gini(p):
        return 2 * p * (1 - p)

    best = None
    for a in range(len(cands)):
        for b in range(a, len(cands)):
            lo, hi = cands[a], cands[b]
            m = (x >= lo) & (x <= hi)
            k = int(m.sum())
            if k < max(3, 0.02 * n) or k == n:
                continue
            rin = y[m].mean()
            if rin <= base:
                continue
            rout = y[~m].mean()
            gain = gini(base) - (k / n) * gini(rin) - ((n - k) / n) * gini(rout)
            if best is None or gain > best[0]:
                best = (gain, float(lo), float(hi), rin, k)
    return best


def analyse(path):
    import numpy as np
    header, rows = load(path)
    goals, X, G, train, test = build(header, rows)
    numeric = [i for i, h in enumerate(header)
               if h[:1].isupper() and i not in goals and not h.endswith("X")]
    # rebuild X with nan preserved for missing values
    def cell(r, i):
        return r[i] if i < len(r) else "?"
    idx = train if train else list(range(len(rows)))
    Xr = np.array([[to_float(cell(rows[k], c)) for c in numeric] for k in idx], float)
    y = (np.nan_to_num(G[idx], nan=0.0) > 0.5).any(axis=1).astype(float)
    base = float(y.mean()) if len(y) else 0.0
    results = []
    for j, c in enumerate(numeric):
        r = best_range(Xr[:, j], y)
        if r:
            results.append((r[0], header[c], r[1], r[2], r[3], r[4]))
    results.sort(key=lambda t: -t[0])
    return results[:6], base, len(idx)


def main():
    path = sys.argv[1]
    top, base, n = analyse(path)
    print(f"Of {n} labelled methods, {base:.1%} have at least one smell (Is_LM+ or Is_FE+).")
    print("Metric ranges that most separate smelly methods from the rest:")
    factors = []
    for gain, name, lo, hi, rate, k in top:
        if lo == hi:
            factors.append({"column": name, "value": lo})
            desc = f"= {lo:g}"
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            desc = f"in [{lo:g}, {hi:g}]"
        print(f"  {name} {desc}: smell rate {rate:.1%} ({k} methods), gain {gain:.4f}")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
