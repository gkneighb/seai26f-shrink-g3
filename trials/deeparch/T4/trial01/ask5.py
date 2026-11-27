import sys
import json

import numpy as np

from ask1 import load
from ask2 import parse_float, GOAL

TOP_FRAC = 0.25
MIN_Z = 3.0


def best_interval(v, exp, base):
    uniq = np.unique(v)
    if len(uniq) < 2:
        return None
    if len(uniq) > 12:
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 13)))
        # snap to actual values
        edges = np.unique([uniq[np.abs(uniq - e).argmin()] for e in edges])
    else:
        edges = uniq
    n = len(v)
    min_n = max(5, int(0.05 * n))
    best = None
    for i in range(len(edges)):
        for j in range(i, len(edges)):
            lo, hi = edges[i], edges[j]
            m = (v >= lo) & (v <= hi)
            k = int(m.sum())
            if k < min_n or k >= n:
                continue
            p = exp[m].mean()
            z = (p - base) / np.sqrt(base * (1 - base) / k)
            if best is None or z > best[0]:
                best = (z, float(lo), float(hi), k, float(p))
    return best


def analyse(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    ys = [parse_float(r[gi]) if len(r) > gi else None for r in rows]
    keep = [i for i, y in enumerate(ys) if y is not None]
    y = np.array([ys[i] for i in keep])
    thr = float(np.quantile(y, 1 - TOP_FRAC))
    exp = (y >= thr).astype(float)
    base = float(exp.mean())
    print(f"Expensive = bill >= {thr:.4g} (top {int(TOP_FRAC*100)}% of {len(y)} runs).")
    found = []
    for j in feat_idx:
        vals = [parse_float(rows[i][j]) if j < len(rows[i]) else None for i in keep]
        ok = np.array([v is not None for v in vals])
        if ok.sum() < 10:
            continue
        v = np.array([x for x in vals if x is not None], float)
        res = best_interval(v, exp[ok], base)
        if res and res[0] >= MIN_Z:
            found.append((res, header[j]))
    found.sort(key=lambda t: -t[0][0])
    factors = []
    print("Knobs most associated with expensive runs:")
    for (z, lo, hi, k, p), name in found[:6]:
        if lo == hi:
            factors.append({"column": name, "value": lo})
            desc = f"{name} = {lo:g}"
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            desc = f"{name} in [{lo:g}, {hi:g}]"
        print(f"  {desc}: {p*100:.0f}% of these {k} runs are expensive "
              f"(vs {base*100:.0f}% overall), score {z:.1f}")
    if not factors:
        print("  No single knob stands out clearly.")
    return factors


def main():
    factors = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
