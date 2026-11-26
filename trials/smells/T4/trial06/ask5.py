import sys
import json
import numpy as np

from ask1 import load
from ask2 import to_float


def gini(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 2 * p * (1 - p)


def gain(y, m):
    n = len(y)
    a, b = y[m], y[~m]
    return gini(y) - (len(a) * gini(a) + len(b) * gini(b)) / n


def analyse(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith("X")
             and not h.endswith("+") and not h.endswith("-")]
    G = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in goals]
                  for r in rows], dtype=float).reshape(len(rows), len(goals))
    known = ~np.all(np.isnan(G), axis=1)
    y = (np.nansum(G, axis=1) > 0.5).astype(float)
    cands = []
    for fi in feats:
        x = np.array([to_float(r[fi]) if fi < len(r) else float("nan") for r in rows])
        ok = known & ~np.isnan(x)
        xv, yv = x[ok], y[ok]
        if len(xv) < 2 or yv.min() == yv.max():
            continue
        u = np.unique(xv)
        if len(u) < 2:
            continue
        best = None
        if len(u) <= 2:
            for v in u:
                m = xv == v
                g = gain(yv, m)
                if best is None or g > best[0]:
                    best = (g, {"column": header[fi], "value": float(v)}, yv[m].mean(), int(m.sum()))
        else:
            ths = np.unique(np.quantile(xv, np.linspace(0.05, 0.95, 37)))
            for t in ths:
                for kind in ("ge", "le"):
                    m = xv >= t if kind == "ge" else xv <= t
                    if m.sum() < 3 or (~m).sum() < 3:
                        continue
                    g = gain(yv, m)
                    if best is None or g > best[0]:
                        if kind == "ge":
                            d = {"column": header[fi], "lo": float(t), "hi": float(xv.max())}
                        else:
                            d = {"column": header[fi], "lo": float(xv.min()), "hi": float(t)}
                        best = (g, d, yv[m].mean(), int(m.sum()))
        if best and best[0] > 0:
            cands.append((best[0], best[1], best[2], best[3], float(yv.mean())))
    cands.sort(key=lambda c: -c[0])
    return cands


def main():
    header, rows = load(sys.argv[1])
    cands = analyse(header, rows)[:6]
    print("Metrics that best separate smelly methods (any of Is_LM+/Is_FE+) from clean ones:")
    for g, d, rate, n, base in cands:
        if "value" in d:
            desc = f"{d['column']} == {d['value']:g}"
        else:
            desc = f"{d['column']} in [{d['lo']:g}, {d['hi']:g}]"
        print(f"  {desc}: smell rate {rate:.2f} over {n} methods (baseline {base:.2f}), gain={g:.4f}")
    factors = [c[1] for c in cands]
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
