import sys
import json

import numpy as np

from ask1 import load, num
from ask2 import GOALS


def feature_names(header):
    out = []
    for i, h in enumerate(header):
        if h in GOALS or h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        if h[:1].isupper():
            out.append((i, h))
    return out


def best_split(v, y):
    ok = np.isfinite(v)
    v = v[ok]
    y = y[ok]
    n = len(v)
    if n < 2 or v.min() == v.max():
        return None
    base_p = y.mean()
    base_g = 2 * base_p * (1 - base_p)
    uniq = np.unique(v)
    if len(uniq) > 60:
        cands = np.unique(np.quantile(v, np.linspace(0.02, 0.98, 49)))
    else:
        cands = uniq[:-1]
    best = None
    for t in cands:
        left = v <= t
        nl = left.sum()
        nr = n - nl
        if nl == 0 or nr == 0:
            continue
        pl = y[left].mean()
        pr = y[~left].mean()
        g = (nl * 2 * pl * (1 - pl) + nr * 2 * pr * (1 - pr)) / n
        gain = base_g - g
        if best is None or gain > best[0]:
            best = (gain, t, pl, pr, v.min(), v.max(), uniq)
    if best is None:
        return None
    gain, t, pl, pr, vmin, vmax, uniq = best
    if pr >= pl:
        nxt = uniq[uniq > t]
        lo = float(nxt.min()) if len(nxt) else float(t)
        return gain, lo, float(vmax), pr, pl, "high"
    return gain, float(vmin), float(t), pl, pr, "low"


def analyse(path):
    header, rows = load(path)
    gi = [header.index(g) for g in GOALS if g in header]
    n = len(rows)
    y = np.zeros(n)
    for i, r in enumerate(rows):
        for j in gi:
            if j < len(r):
                x = num(r[j])
                if x == x and x > 0:
                    y[i] = 1
    res = []
    for i, h in feature_names(header):
        v = np.array([num(r[i]) if i < len(r) else float("nan") for r in rows], dtype=float)
        s = best_split(v, y)
        if s is None:
            continue
        res.append((s[0], h, s))
    res.sort(key=lambda t: -t[0])
    return y, res


def main():
    y, res = analyse(sys.argv[1])
    print(f"Smelly methods (long method or feature envy): {int(y.sum())} of {len(y)} "
          f"({y.mean():.1%})")
    print("Metrics that best separate smelly from clean methods:")
    factors = []
    for gain, h, s in res[:6]:
        _, lo, hi, p_in, p_out, side = s
        lo_f = int(lo) if float(lo).is_integer() else round(lo, 4)
        hi_f = int(hi) if float(hi).is_integer() else round(hi, 4)
        print(f"- {h} in [{lo_f}, {hi_f}]: smell rate {p_in:.1%} inside vs {p_out:.1%} outside "
              f"(gini gain {gain:.4f})")
        factors.append({"column": h, "lo": lo_f, "hi": hi_f})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
