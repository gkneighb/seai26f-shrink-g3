import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def best_candidate(col, expensive, base):
    ok = ~np.isnan(col)
    if ok.sum() < 8:
        return None
    u = np.unique(col[ok])
    if len(u) < 2:
        return None
    if len(u) <= 12:
        vals = list(u)
        few = True
    else:
        vals = list(np.unique(np.quantile(col[ok], np.linspace(0, 1, 11))))
        few = False
    best = None
    nmin = max(3, int(0.05 * ok.sum()))
    for i in range(len(vals)):
        for j in range(i, len(vals)):
            if i == j and not few:
                continue
            if i == 0 and j == len(vals) - 1:
                continue
            m = ok & (col >= vals[i]) & (col <= vals[j])
            n = int(m.sum())
            if n < nmin:
                continue
            p = expensive[m].mean()
            z = (p - base) / np.sqrt(base * (1 - base) / n)
            if best is None or z > best[0]:
                best = (z, vals[i], vals[j], n, p)
    return best


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    y = np.array([to_float(r[gi]) if len(r) > gi else np.nan for r in rows], dtype=float)
    y = np.where(np.array([v is None for v in y]), np.nan, y)
    known = ~np.isnan(y)
    thr = np.quantile(y[known], 0.75)
    expensive_all = (y >= thr).astype(float)

    results = []
    for j, h in enumerate(header):
        if j == gi or h.endswith("X"):
            continue
        col = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            if len(r) > j:
                v = to_float(r[j])
                if v is not None:
                    col[i] = v
        m = known
        c = col[m]
        e = expensive_all[m]
        base = e.mean()
        if base <= 0 or base >= 1:
            continue
        b = best_candidate(c, e, base)
        if b is None or b[0] < 2.5:
            continue
        results.append((b[0], h, b))

    results.sort(key=lambda t: -t[0])
    print(f"Expensive runs = bills >= {thr:.4f} (top quarter of {int(known.sum())} runs).")
    print("Knob settings where expensive runs concentrate:")
    factors = []
    for z, h, (zz, lo, hi, n, p) in results[:6]:
        if lo == hi:
            factors.append({"column": h, "value": float(lo)})
            desc = f"{h} = {lo:g}"
        else:
            factors.append({"column": h, "lo": float(lo), "hi": float(hi)})
            desc = f"{h} in [{lo:g}, {hi:g}]"
        print(f"  {desc}: {p*100:.0f}% of {n} runs are expensive (baseline 25%), z={z:.1f}")
    if not factors:
        print("  no clear knob stands out")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
