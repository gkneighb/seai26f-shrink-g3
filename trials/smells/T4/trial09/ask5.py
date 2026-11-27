import sys
import json

from ask1 import load, num


def analyze(header, rows):
    import numpy as np
    goals = [h for h in header if h.endswith("+")]
    gidx = [header.index(g) for g in goals]
    cols = [i for i, h in enumerate(header)
            if h not in goals and h[:1].isupper() and not h.endswith("X")]
    keep, y = [], []
    for r in rows:
        vals = [num(r[i]) if i < len(r) and r[i] != "?" else None for i in gidx]
        if all(v is None for v in vals):
            continue
        keep.append(r)
        y.append(1 if any(v == 1 for v in vals if v is not None) else 0)
    y = np.array(y)
    if len(y) == 0 or y.sum() == 0:
        return [], goals, 0.0, 0
    base = y.mean()
    cands = []
    for i in cols:
        idx, v = [], []
        for k, r in enumerate(keep):
            x = num(r[i]) if i < len(r) and r[i] != "?" else None
            if x is not None:
                idx.append(k)
                v.append(x)
        if len(v) < 5:
            continue
        v = np.array(v)
        yy = y[idx]
        u = np.unique(v)
        if len(u) < 2:
            continue
        if len(u) > 25:
            ts = np.unique(np.quantile(v, np.linspace(0.05, 0.95, 19)))
        else:
            ts = u
        opts = []
        for t in ts:
            opts.append((float(t), float(u.max())))
            opts.append((float(u.min()), float(t)))
        if len(u) <= 3:
            for t in u:
                opts.append((float(t), float(t)))
        best = None
        for lo, hi in opts:
            m = (v >= lo) & (v <= hi)
            n = int(m.sum())
            if n < max(5, 0.03 * len(v)) or n == len(v):
                continue
            p = yy[m].mean()
            s = (p - base) * np.sqrt(n)
            if s > 0 and (best is None or s > best[0]):
                best = (s, lo, hi, p, n)
        if best:
            cands.append((best[0], header[i], best[1], best[2], best[3], best[4]))
    cands.sort(key=lambda c: -c[0])
    return cands[:6], goals, float(base), len(y)


def main():
    header, rows = load(sys.argv[1])
    cands, goals, base, n = analyze(header, rows)
    print(f"Smelly = any of {', '.join(goals)} equal to 1; base rate {base:.2f} over {n} labelled rows.")
    print("Metrics/ranges most associated with smelly methods:")
    factors = []
    for s, col, lo, hi, p, cnt in cands:
        print(f"{col} in [{lo:g}, {hi:g}]: {p:.2f} smelly among {cnt} rows (score {s:.2f})")
        if lo == hi:
            factors.append({"column": col, "value": lo})
        else:
            factors.append({"column": col, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
