import sys
import json

from ask1 import load, num
from ask2 import feature_cols


def gini(p):
    return 2 * p * (1 - p)


def best_interval(vals, y):
    import numpy as np
    vals = np.asarray(vals, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    base = y.mean()
    parent = gini(base)
    uniq = np.unique(vals)
    if len(uniq) < 2:
        return None
    if len(uniq) > 40:
        cands = np.unique(np.quantile(vals, np.linspace(0.02, 0.98, 49)))
    else:
        cands = uniq
    best = None

    def consider(mask, lo, hi):
        nonlocal best
        k = mask.sum()
        if k < max(5, 0.02 * n) or k > n - 5:
            return
        pin = y[mask].mean()
        pout = y[~mask].mean()
        if pin <= pout:
            return
        gain = parent - (k / n * gini(pin) + (n - k) / n * gini(pout))
        if best is None or gain > best[0]:
            best = (gain, lo, hi, pin, pout, int(k))

    mn, mx = uniq[0], uniq[-1]
    for t in cands:
        consider(vals >= t, t, mx)
        consider(vals <= t, mn, t)
    if len(uniq) <= 12:
        for t in uniq:
            consider(vals == t, t, t)
    return best


def clean(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def analyse(header, rows):
    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = feature_cols(header)
    keep = []
    y = []
    for k, r in enumerate(rows):
        vs = [num(r[g]) for g in gi if g < len(r)]
        vs = [v for v in vs if v is not None]
        if not vs:
            continue
        keep.append(k)
        y.append(1 if any(v > 0 for v in vs) else 0)
    res = []
    if not y or len(set(y)) < 2:
        return res, sum(y), len(y)
    for f in feats:
        vals = []
        yy = []
        for k, lab in zip(keep, y):
            r = rows[k]
            v = num(r[f]) if f < len(r) else None
            if v is None:
                continue
            vals.append(v)
            yy.append(lab)
        if len(vals) < 10:
            continue
        b = best_interval(vals, yy)
        if b:
            res.append((b[0], header[f], b))
    res.sort(key=lambda t: -t[0])
    return res, sum(y), len(y)


def main():
    header, rows = load(sys.argv[1])
    res, pos, tot = analyse(header, rows)
    print(f"{pos} of {tot} methods have at least one smell (Long Method or Feature Envy).")
    print("Metrics that best separate smelly methods (value range, smell rate inside vs outside):")
    factors = []
    for gain, name, b in res[:6]:
        _, lo, hi, pin, pout, k = b
        print(f"  {name} in [{clean(lo)}, {clean(hi)}]: smell rate {pin:.2f} inside "
              f"(n={k}) vs {pout:.2f} outside")
        if lo == hi:
            factors.append({"column": name, "value": clean(lo)})
        else:
            factors.append({"column": name, "lo": clean(lo), "hi": clean(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
