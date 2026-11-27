import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    data = np.full((len(rows), len(header)), np.nan)
    for i, row in enumerate(rows):
        for j, v in enumerate(row[:len(header)]):
            try:
                data[i, j] = float(v) if v.strip() != "?" else np.nan
            except ValueError:
                pass
    return header, data


def gini(p):
    return 2 * p * (1 - p)


def gain(mask, y):
    n = len(y)
    k = mask.sum()
    if k == 0 or k == n:
        return 0.0, 0.0, 0.0
    p_all = y.mean()
    pin = y[mask].mean()
    pout = y[~mask].mean()
    g = gini(p_all) - (k / n * gini(pin) + (n - k) / n * gini(pout))
    return g, pin, pout


def best_for_column(x, y):
    ok = ~np.isnan(x)
    xv, yv = x[ok], y[ok]
    if len(xv) == 0:
        return None
    u = np.unique(xv)
    if len(u) < 2:
        return None
    cands = u if len(u) <= 40 else np.unique(np.quantile(xv, np.linspace(0, 1, 41)))
    best = None
    base = yv.mean()
    for c in cands:
        options = [(c, c), (c, u[-1]), (u[0], c)]
        for lo, hi in options:
            m = (xv >= lo) & (xv <= hi)
            g, pin, pout = gain(m, yv)
            if pin <= base:
                continue
            if best is None or g > best[0]:
                best = (g, lo, hi, pin, m.mean())
    return best


def main():
    header, data = load(sys.argv[1])
    ig = [j for j, h in enumerate(header) if h.endswith("X")]
    goals = [j for j, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    y = np.zeros(len(data))
    for j in goals:
        y = np.maximum(y, np.nan_to_num(data[:, j]) == 1)
    print(f"{len(y)} methods, {int(y.sum())} smelly ({y.mean():.1%}) on Is_LM+ or Is_FE+")
    res = []
    for j, h in enumerate(header):
        if j in goals or j in ig:
            continue
        b = best_for_column(data[:, j], y)
        if b and b[0] > 0:
            res.append((b[0], h, b[1], b[2], b[3], b[4]))
    res.sort(reverse=True)
    res = res[:6]
    factors = []
    print("Metrics most associated with smelly methods:")
    for g, h, lo, hi, p, frac in res:
        lo_i = int(lo) if float(lo).is_integer() else float(lo)
        hi_i = int(hi) if float(hi).is_integer() else float(hi)
        print(f"  {h} in [{lo_i}, {hi_i}]: {p:.1%} smelly inside "
              f"({frac:.1%} of methods), gain {g:.4f}")
        if lo == hi:
            factors.append({"column": h, "value": lo_i})
        else:
            factors.append({"column": h, "lo": lo_i, "hi": hi_i})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
