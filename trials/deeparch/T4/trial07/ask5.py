import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def columns(header, rows):
    gi = header.index(GOAL)
    feats = [i for i, h in enumerate(header)
             if i != gi and not h.endswith("X")]
    data = []
    for r in rows:
        if len(r) < len(header):
            r = list(r) + ["?"] * (len(header) - len(r))
        y = to_float(r[gi])
        if y is None:
            continue
        data.append((y, [to_float(r[i]) for i in feats]))
    y = np.array([d[0] for d in data], dtype=float)
    cols = {}
    for k, i in enumerate(feats):
        cols[header[i]] = np.array(
            [np.nan if d[1][k] is None else d[1][k] for d in data], dtype=float)
    return y, cols


def tstat(y, mask):
    a, b = y[mask], y[~mask]
    if len(a) < 3 or len(b) < 3:
        return -1e9
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / len(a) + vb / len(b))
    if se == 0:
        return 0.0
    return float((a.mean() - b.mean()) / se)


def best_for_column(y, x):
    ok = ~np.isnan(x)
    if ok.sum() < 10:
        return None
    xv, yv = x[ok], y[ok]
    uniq = np.unique(xv)
    if len(uniq) < 2:
        return None
    if len(uniq) <= 12:
        grid = uniq
    else:
        grid = np.unique(np.quantile(xv, np.linspace(0, 1, 13)))
    minn = max(5, int(0.05 * len(xv)))
    best = None
    for i in range(len(grid)):
        for j in range(i, len(grid)):
            lo, hi = grid[i], grid[j]
            if lo == grid[0] and hi == grid[-1]:
                continue
            m = (xv >= lo) & (xv <= hi)
            if m.sum() < minn:
                continue
            t = tstat(yv, m)
            if best is None or t > best[0] + 1e-9:
                best = (t, lo, hi, int(m.sum()),
                        float(yv[m].mean()), float(yv[~m].mean()))
    return best


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else v


def main():
    path = sys.argv[1]
    header, rows = load(path)
    y, cols = columns(header, rows)
    print(f"{len(y)} runs with a bill; mean {y.mean():.4f}, "
          f"median {np.median(y):.4f}, 75th pct {np.quantile(y, 0.75):.4f}")
    found = []
    for name, x in cols.items():
        b = best_for_column(y, x)
        if b is not None and b[0] > 3:
            found.append((b[0], name, b))
    found.sort(key=lambda t: -t[0])
    factors = []
    print("Knob settings associated with higher bills (most important first):")
    for t, name, b in found[:6]:
        _, lo, hi, n, mi, mo = b
        if lo == hi:
            factors.append({"column": name, "value": fmt(lo)})
            desc = f"= {fmt(lo)}"
        else:
            factors.append({"column": name, "lo": fmt(lo), "hi": fmt(hi)})
            desc = f"in [{fmt(lo)}, {fmt(hi)}]"
        print(f"  {name} {desc}: n={n}, mean bill {mi:.4f} vs {mo:.4f} "
              f"elsewhere (t={t:.1f})")
    if not factors:
        print("  No knob stands out clearly.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
