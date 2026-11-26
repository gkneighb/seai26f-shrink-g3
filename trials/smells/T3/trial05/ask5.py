import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def best_interval(x, y, base):
    vals = np.unique(x)
    if len(vals) < 2:
        return None
    if len(vals) > 25:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 26)))
    else:
        edges = vals
    n = len(x)
    best = None
    for i in range(len(edges)):
        for j in range(i, len(edges)):
            lo, hi = edges[i], edges[j]
            if lo == vals[0] and hi == vals[-1]:
                continue
            m = (x >= lo) & (x <= hi)
            k = m.sum()
            if k < max(5, 0.03 * n):
                continue
            p = y[m].mean()
            score = k * (p - base) ** 2 if p > base else 0
            if best is None or score > best[0]:
                best = (score, lo, hi, k, p)
    return best


def analyze(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    y = np.zeros(len(rows))
    for g in goals:
        for r_i, r in enumerate(rows):
            try:
                if float(r[idx[g]]) == 1:
                    y[r_i] = 1
            except ValueError:
                pass
    base = y.mean()
    print(f"Rows: {len(rows)}; smelly (LM+ or FE+): {int(y.sum())} ({base:.1%})")
    res = []
    for h in header:
        if h in goals or h.endswith("X"):
            continue
        col = []
        ok = []
        for r_i, r in enumerate(rows):
            try:
                v = float(r[idx[h]])
                col.append(v)
                ok.append(r_i)
            except (ValueError, IndexError):
                pass
        if len(col) < 10:
            continue
        x = np.array(col)
        yy = y[ok]
        b = best_interval(x, yy, base)
        if b and b[0] > 0:
            res.append((b[0], h, b[1], b[2], b[3], b[4]))
    res.sort(reverse=True)
    factors = []
    print("Metrics that best separate smelly methods:")
    for s, h, lo, hi, k, p in res[:6]:
        print(f"  {h} in [{lo:g}, {hi:g}]: {k} methods, {p:.1%} smelly (base {base:.1%})")
        if lo == hi:
            factors.append({"column": h, "value": float(lo) if lo != int(lo) else int(lo)})
        else:
            factors.append({"column": h, "lo": float(lo), "hi": float(hi)})
    return factors


def main():
    factors = analyze(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
