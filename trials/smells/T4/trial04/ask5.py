import sys
import json

from ask1 import load, build


def factors(path, top=6):
    import numpy as np
    header, rows = load(path)
    X, goals, feats = build(header, rows)
    n = len(rows)
    if n == 0 or not goals:
        return header, []
    G = np.nan_to_num(X[:, goals], nan=0.0)
    y = (G.max(axis=1) > 0).astype(float)
    base = y.mean()
    if base <= 0 or base >= 1:
        return header, []
    res = []
    for f in feats:
        v = X[:, f]
        ok = ~np.isnan(v)
        vv, yy = v[ok], y[ok]
        if len(vv) < 2:
            continue
        u = np.unique(vv)
        if len(u) < 2:
            continue
        if len(u) <= 20:
            edges = u
        else:
            edges = np.unique(np.quantile(vv, np.linspace(0, 1, 21)))
        best = None
        for i, lo in enumerate(edges):
            for hi in edges[i:]:
                m = (vv >= lo) & (vv <= hi)
                c = int(m.sum())
                if c < 5 or c == len(vv):
                    continue
                r = yy[m].mean()
                if r <= base:
                    continue
                s = c * (r - base) ** 2 / (base * (1 - base))
                if best is None or s > best[0]:
                    best = (s, lo, hi, r, c)
        if best:
            res.append((best, f, len(u)))
    res.sort(key=lambda t: -t[0][0])
    out = []
    print(f"Smelly methods (any of the goals = 1): {int(y.sum())} of {n} (rate {base:.3f})")
    print("Metrics that best separate smelly methods:")
    for (s, lo, hi, r, c), f, nu in res[:top]:
        name = header[f]
        lo_f, hi_f = float(lo), float(hi)
        if lo_f == hi_f:
            out.append({"column": name, "value": lo_f})
            print(f"  {name} = {lo_f:g}: smell rate {r:.3f} ({c} methods)")
        else:
            out.append({"column": name, "lo": lo_f, "hi": hi_f})
            print(f"  {name} in [{lo_f:g}, {hi_f:g}]: smell rate {r:.3f} ({c} methods)")
    return header, out


def main():
    path = sys.argv[1]
    header, out = factors(path)
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
