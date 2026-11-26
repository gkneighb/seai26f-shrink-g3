import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_f(s):
    try:
        return float(s)
    except Exception:
        return np.nan


def best_interval(x, y, base, minsup):
    ok = ~np.isnan(x)
    x = x[ok]
    yy = y[ok]
    if len(x) == 0:
        return None
    u = np.unique(x)
    if len(u) < 2:
        return None
    if len(u) > 25:
        cands = np.unique(np.quantile(x, np.linspace(0, 1, 26)))
    else:
        cands = u
    best = None
    sd = np.sqrt(base * (1 - base)) or 1e-9
    for i, lo in enumerate(cands):
        for hi in cands[i:]:
            if lo == cands[0] and hi == cands[-1]:
                continue
            m = (x >= lo) & (x <= hi)
            n = m.sum()
            if n < minsup:
                continue
            p = yy[m].mean()
            z = (p - base) * np.sqrt(n) / sd
            if best is None or z > best[0]:
                best = (z, lo, hi, n, p)
    return best


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    N = len(rows)
    y = np.zeros(N)
    for g in goals:
        v = np.array([to_f(r[g]) if g < len(r) else np.nan for r in rows])
        y = np.maximum(y, np.nan_to_num(v) > 0)
    base = y.mean()
    print(f"{N} methods, {int(y.sum())} smelly (LM+ or FE+), base rate {base:.3f}")
    if N == 0 or base in (0, 1):
        print('RESULT {"factors": []}')
        return
    minsup = max(5, int(0.02 * N))
    res = []
    for c in feats:
        x = np.array([to_f(r[c]) if c < len(r) else np.nan for r in rows])
        b = best_interval(x, y, base, minsup)
        if b and b[0] > 0:
            res.append((b[0], header[c], b[1], b[2], b[3], b[4]))
    res.sort(reverse=True)
    res = res[:6]
    factors = []
    print("Metrics most associated with smelly methods:")
    for z, name, lo, hi, n, p in res:
        print(f"  {name} in [{lo:g}, {hi:g}]: {n} methods, {p:.1%} smelly "
              f"(base {base:.1%}), score {z:.1f}")
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": float(lo), "hi": float(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
