import json
import sys

import numpy as np

from ask1 import load, to_float


def best_segment(v, y, minfrac=0.05):
    ok = ~np.isnan(v)
    v, y = v[ok], y[ok]
    n = len(v)
    if n < 20:
        return None
    u = np.unique(v)
    if len(u) < 2:
        return None
    if len(u) <= 12:
        edges = u
    else:
        q = np.quantile(v, np.linspace(0, 1, 13))
        edges = np.unique([u[np.abs(u - x).argmin()] for x in q])
    best = None
    mn = max(5, int(minfrac * n))
    for a in range(len(edges)):
        for b in range(a, len(edges)):
            lo, hi = edges[a], edges[b]
            m = (v >= lo) & (v <= hi)
            ni = int(m.sum())
            no = n - ni
            if ni < mn or no < mn:
                continue
            yi, yo = y[m], y[~m]
            se = np.sqrt(yi.var(ddof=1) / ni + yo.var(ddof=1) / no)
            if se <= 0:
                continue
            t = (yi.mean() - yo.mean()) / se
            if best is None or t > best[0]:
                best = (float(t), float(lo), float(hi), ni,
                        float(yi.mean()), float(yo.mean()))
    return best


def analyse(path, subset=None):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != gi and j not in ignore]
    idx, ys = [], []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        g = to_float(r[gi]) if gi < len(r) else None
        if g is None:
            continue
        idx.append(i)
        ys.append(g)
    y = np.array(ys, dtype=float)
    if len(y) < 20:
        print("Too few rows with a bill to explain.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    print(f"{len(y)} runs; median bill {np.median(y):.4g}, "
          f"mean {y.mean():.4g}, max {y.max():.4g}")
    res = []
    for j in feat:
        v = np.array([(to_float(rows[i][j]) if j < len(rows[i]) else None)
                      if True else None for i in idx], dtype=object)
        v = np.array([np.nan if x is None else x for x in v], dtype=float)
        ok = ~np.isnan(v)
        b = best_segment(v, y[ok] if False else np.where(ok, y, np.nan)[ok]
                         if False else y)
        if b is not None and b[0] > 0:
            res.append((b, header[j]))
    res.sort(key=lambda t: -t[0][0])
    print("Settings associated with higher bills (Welch t, mean inside vs outside):")
    factors = []
    for (t, lo, hi, ni, mi, mo), name in res:
        if t < 2.5 or len(factors) >= 6:
            continue
        if lo == hi:
            f = {"column": name, "value": lo}
            d = f"{name} = {lo:g}"
        else:
            f = {"column": name, "lo": lo, "hi": hi}
            d = f"{name} in [{lo:g}, {hi:g}]"
        factors.append(f)
        print(f"  {d}: n={ni}, mean bill {mi:.4g} vs {mo:.4g} elsewhere (t={t:.1f})")
    if not factors:
        print("  No knob stands out clearly.")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    analyse(sys.argv[1], subset)


if __name__ == "__main__":
    main()
