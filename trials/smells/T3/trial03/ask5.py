import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    data = np.full((len(rows), len(header)), np.nan)
    for i, row in enumerate(rows):
        for j, v in enumerate(row[:len(header)]):
            v = v.strip()
            if v == "?" or v == "":
                continue
            try:
                data[i, j] = float(v)
            except ValueError:
                pass
    return header, data


def gini(p):
    return 2 * p * (1 - p)


def best_interval(x, y):
    ok = ~np.isnan(x)
    xs, ys = x[ok], y[ok]
    n = len(xs)
    if n == 0 or xs.min() == xs.max():
        return None
    base = gini(ys.mean())
    u = np.unique(xs)
    if len(u) > 60:
        u = np.unique(np.quantile(xs, np.linspace(0, 1, 61)))
    lo_all, hi_all = xs.min(), xs.max()
    best = None
    for t in u:
        for lo, hi in ((t, hi_all), (lo_all, t)):
            m = (xs >= lo) & (xs <= hi)
            k = m.sum()
            if k == 0 or k == n:
                continue
            pi, po = ys[m].mean(), ys[~m].mean()
            g = base - (k / n * gini(pi) + (n - k) / n * gini(po))
            if best is None or g > best[0]:
                best = (g, lo, hi, pi, po, k)
    return best


def num(v):
    v = float(v)
    return int(v) if v == int(v) else v


def main():
    header, data = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    y = np.zeros(len(data))
    for g in goals:
        y = np.maximum(y, np.nan_to_num(data[:, g]) > 0)
    print("Rows: %d, smelly (any goal): %d (%.1f%%)" % (len(y), y.sum(), 100 * y.mean()))
    for g in goals:
        print("  %s: %d" % (header[g], int(np.nansum(data[:, g] > 0))))
    res = []
    for j in feats:
        b = best_interval(data[:, j], y)
        if b:
            res.append((b, j))
    res.sort(key=lambda t: -t[0][0])
    factors = []
    print("\nMetrics that best separate smelly methods:")
    for b, j in res[:6]:
        g, lo, hi, pi, po, k = b
        print("  %s in [%s, %s]: %.1f%% smelly inside (%d methods) vs %.1f%% outside (gain %.4f)"
              % (header[j], num(lo), num(hi), 100 * pi, k, 100 * po, g))
        factors.append({"column": header[j], "lo": num(lo), "hi": num(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
