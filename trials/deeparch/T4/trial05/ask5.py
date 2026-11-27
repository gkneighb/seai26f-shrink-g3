import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def analyze(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feats = [k for k, h in enumerate(header) if k != gi and not h.endswith("X")]
    keep = [r for r in rows if len(r) > gi and to_float(r[gi]) is not None]
    y = np.array([to_float(r[gi]) for r in keep], dtype=float)
    if len(y) < 4:
        print("Not enough data.")
        return []
    thr = np.quantile(y, 0.75)
    exp = y >= thr
    if exp.all() or not exp.any():
        exp = y > np.median(y)
    p0 = exp.mean()
    n = len(y)
    print(f"{n} runs; expensive = bill >= {thr:.4g} (top quarter, {int(exp.sum())} runs); "
          f"median bill {np.median(y):.4g}")
    cands = []
    for k in feats:
        name = header[k]
        col = [to_float(r[k]) if k < len(r) else None for r in keep]
        ok = np.array([v is not None for v in col])
        if ok.sum() < 4:
            continue
        x = np.array([v if v is not None else np.nan for v in col], dtype=float)
        uniq = np.unique(x[ok])
        if len(uniq) < 2:
            continue
        if len(uniq) > 15:
            uniq = np.unique(np.quantile(x[ok], np.linspace(0, 1, 16)))
            uniq = np.unique(uniq)
        best = None
        for i in range(len(uniq)):
            for j in range(i, len(uniq)):
                lo, hi = uniq[i], uniq[j]
                m = ok & (x >= lo) & (x <= hi)
                ni = int(m.sum())
                if ni < max(5, 0.05 * n) or ni > 0.7 * n:
                    continue
                pin = exp[m].mean()
                if pin <= p0:
                    continue
                z = (pin - p0) * np.sqrt(ni) / np.sqrt(p0 * (1 - p0))
                if best is None or z > best[0]:
                    best = (z, lo, hi, ni, pin, y[m].mean(), y[~m].mean() if (~m).any() else np.nan)
        if best:
            cands.append((best, name))
    cands.sort(key=lambda t: -t[0][0])
    factors = []
    for (z, lo, hi, ni, pin, my_in, my_out), name in cands[:6]:
        if z < 2.5:
            continue
        lo_f, hi_f = float(lo), float(hi)
        if lo_f == hi_f:
            factors.append({"column": name, "value": lo_f})
            desc = f"{name} = {lo_f:g}"
        else:
            factors.append({"column": name, "lo": lo_f, "hi": hi_f})
            desc = f"{name} in [{lo_f:g}, {hi_f:g}]"
        print(f"{desc}: {ni} runs, {pin*100:.0f}% expensive (vs {p0*100:.0f}% overall); "
              f"mean bill {my_in:.4g} inside vs {my_out:.4g} outside; score {z:.1f}")
    if not factors:
        print("No knob clearly separates expensive runs.")
    return factors


def main():
    factors = analyze(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
