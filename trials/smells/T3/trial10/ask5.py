import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def best_range(x, y):
    m = ~np.isnan(x)
    x = x[m]
    y = y[m]
    P = y.sum()
    N = len(y) - P
    if P == 0 or N == 0 or len(x) == 0:
        return None
    u = np.unique(x)
    if len(u) < 2:
        return None
    if len(u) > 60:
        cands = np.unique(np.quantile(x, np.linspace(0, 1, 61)))
    else:
        cands = u
    mn, mx = x.min(), x.max()
    best = None
    for t in cands:
        for side in (">=", "<="):
            sel = x >= t if side == ">=" else x <= t
            tpr = y[sel].sum() / P
            fpr = (sel & (y == 0)).sum() / N
            sc = tpr - fpr
            if best is None or sc > best[0]:
                lo, hi = (t, mx) if side == ">=" else (mn, t)
                best = (sc, float(lo), float(hi), tpr, fpr)
    return best


def main():
    header, rows = load(sys.argv[1])
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    ign = [h for h in header if h.endswith("X")]
    feats = [h for h in header if h not in goals and h not in ign and h[0].isupper()]

    def val(v):
        try:
            return float(v)
        except ValueError:
            return np.nan

    y = np.zeros(len(rows))
    for g in goals:
        col = np.array([val(r[idx[g]]) for r in rows])
        y = np.maximum(y, np.nan_to_num(col) > 0)
    print(f"Rows: {len(rows)}, smelly (any of {goals}): {int(y.sum())}")

    res = []
    for f in feats:
        x = np.array([val(r[idx[f]]) if idx[f] < len(r) else np.nan for r in rows])
        b = best_range(x, y)
        if b:
            res.append((b[0], f, b))
    res.sort(key=lambda t: -t[0])
    print("Metrics that best separate smelly methods (score = hit rate - false alarm rate):")
    for sc, f, b in res[:10]:
        print(f"  {f}: {b[1]:g} .. {b[2]:g}  score={sc:.3f} "
              f"smelly covered={b[3]:.2f} clean covered={b[4]:.2f}")
    factors = []
    for sc, f, b in res[:6]:
        if sc <= 0:
            continue
        factors.append({"column": f, "lo": b[1], "hi": b[2]})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
