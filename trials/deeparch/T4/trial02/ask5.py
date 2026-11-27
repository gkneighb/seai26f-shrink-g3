import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL, is_ignored


def tstat(y, mask):
    n1 = int(mask.sum())
    n2 = len(y) - n1
    if n1 < 5 or n2 < 5:
        return -1e9
    a, b = y[mask], y[~mask]
    se = np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n2) + 1e-12
    return (a.mean() - b.mean()) / se


def best_for_column(x, y):
    ok = ~np.isnan(x)
    x = x[ok]
    y = y[ok]
    if len(x) < 20:
        return None
    uniq = np.unique(x)
    if len(uniq) < 2:
        return None
    if len(uniq) <= 12:
        cuts = uniq
    else:
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
    best = None
    for i in range(len(cuts)):
        for j in range(i, len(cuts)):
            lo, hi = cuts[i], cuts[j]
            if lo == uniq[0] and hi == uniq[-1]:
                continue
            mask = (x >= lo) & (x <= hi)
            frac = mask.mean()
            if frac > 0.7:
                continue
            t = tstat(y, mask)
            if best is None or t > best[0]:
                best = (t, lo, hi, mask.sum(), y[mask].mean(), y[~mask].mean())
    return best


def analyse(header, rows):
    goal = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != goal and not is_ignored(h)]
    idx = []
    y = []
    for i, r in enumerate(rows):
        v = to_float(r[goal]) if len(r) > goal else None
        if v is not None:
            idx.append(i)
            y.append(v)
    y = np.array(y)
    results = []
    for j in feat:
        x = np.array([(to_float(rows[i][j]) if j < len(rows[i]) else None) or
                      (0.0 if (j < len(rows[i]) and to_float(rows[i][j]) == 0.0) else np.nan)
                      for i in idx], dtype=float)
        b = best_for_column(x, y)
        if b is not None:
            results.append((b, header[j]))
    results.sort(key=lambda t: -t[0][0])
    return results, float(y.mean()), float(np.median(y))


def main():
    header, rows = load(sys.argv[1])
    results, mean, med = analyse(header, rows)
    print("Overall bill: mean %.4f, median %.4f" % (mean, med))
    print("Knob settings most associated with expensive runs (t = strength):")
    factors = []
    for (t, lo, hi, n, mi, mo), name in results:
        if t < 3 or len(factors) >= 6:
            continue
        if lo == hi:
            lo_i = int(lo) if float(lo).is_integer() else float(lo)
            factors.append({"column": name, "value": lo_i})
            desc = "%s = %s" % (name, lo_i)
        else:
            factors.append({"column": name, "lo": float(lo), "hi": float(hi)})
            desc = "%s in [%.4g, %.4g]" % (name, lo, hi)
        print("%s: n=%d, mean bill %.4f inside vs %.4f outside (t=%.1f)"
              % (desc, n, mi, mo, t))
    if not factors:
        print("No knob stands out clearly.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
