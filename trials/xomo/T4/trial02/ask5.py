import sys
import json

import numpy as np

from ask1 import load, rank, to_float
from ask2 import feature_indexes


def candidate_points(vals):
    u = np.unique(vals)
    if len(u) <= 12:
        return list(u)
    qs = np.unique(np.quantile(vals, np.linspace(0, 1, 11), method="nearest"))
    return list(qs)


def analyse(header, rows, frac_bad=0.25):
    _, scored = rank(header, rows)
    if not scored:
        return [], 0
    idx = [s[1] for s in scored]
    k = max(1, int(round(len(idx) * frac_bad)))
    bad = np.zeros(len(idx), bool)
    bad[len(idx) - k:] = True  # scored sorted ascending, worst last
    base = bad.mean()
    N = len(idx)
    found = []
    for ci in feature_indexes(header):
        col = np.array([to_float(rows[n][ci]) if ci < len(rows[n]) else None
                        or np.nan for n in idx], dtype=float) if False else None
        col = np.array([(to_float(rows[n][ci]) if ci < len(rows[n]) else None)
                        for n in idx], dtype=object)
        ok = np.array([v is not None for v in col])
        if ok.sum() < 10:
            continue
        v = np.array([x if x is not None else np.nan for x in col], dtype=float)
        pts = candidate_points(v[ok])
        best = None
        for a in range(len(pts)):
            for b in range(a, len(pts)):
                lo, hi = pts[a], pts[b]
                if a == 0 and b == len(pts) - 1:
                    continue
                m = ok & (v >= lo) & (v <= hi)
                c = m.sum()
                if c < 0.05 * N:
                    continue
                rate = bad[m].mean()
                s = (rate - base) * np.sqrt(c / N)
                if best is None or s > best[0]:
                    best = (s, lo, hi, rate, c)
        if best and best[0] > 0:
            found.append((best[0], header[ci], best[1], best[2], best[3], best[4]))
    found.sort(key=lambda t: -t[0])
    return found[:6], base


def main():
    path = sys.argv[1]
    header, rows = load(path)
    found, base = analyse(header, rows)
    print("Bad plans = worst 25% by distance to ideal over EFFORT, MONTHS, DEFECTS, RISKS.")
    print(f"Base rate of bad plans: {base:.2f}")
    print("Conditions most associated with bad plans (most important first):")
    factors = []
    for s, name, lo, hi, rate, c in found:
        if lo == hi:
            desc = f"{name} = {lo:g}"
            factors.append({"column": name, "value": float(lo)})
        else:
            desc = f"{name} in {lo:g}..{hi:g}"
            factors.append({"column": name, "lo": float(lo), "hi": float(hi)})
        print(f"  {desc}: {rate:.0%} of such plans are bad ({c} plans)")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
