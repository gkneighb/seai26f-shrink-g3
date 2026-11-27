import sys
import csv
import json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def best_interval(x, y):
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    if len(x) == 0 or y.sum() == 0:
        return None
    base = y.mean()
    u = np.unique(x)
    if len(u) < 2:
        return None
    if len(u) > 25:
        cands = np.unique(np.quantile(x, np.linspace(0, 1, 26)))
    else:
        cands = u
    best = None
    for i, lo in enumerate(cands):
        for hi in cands[i:]:
            m = (x >= lo) & (x <= hi)
            n = m.sum()
            if n == 0 or n == len(x):
                continue
            rate = y[m].mean()
            score = (rate - base) * n
            if rate > base and (best is None or score > best[0]):
                best = (score, lo, hi, rate, n)
    return best


def fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 4)


def main():
    path = sys.argv[1]
    rows = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    gpos = [i for i in goals if header[i].endswith("+")]
    n = len(data)
    if n == 0:
        print("No data")
        print('RESULT {"factors": []}')
        return
    y = np.zeros(n)
    for g in gpos:
        v = np.array([to_float(r[g]) for r in data])
        y = np.maximum(y, np.nan_to_num(v) == 1)
    print(f"Rows: {n}, smelly (Is_LM+ or Is_FE+): {int(y.sum())} ({y.mean():.1%})")
    for g in gpos:
        v = np.nan_to_num(np.array([to_float(r[g]) for r in data]))
        print(f"  {header[g]}: {int((v == 1).sum())}")
    results = []
    for i in feats:
        x = np.array([to_float(r[i]) for r in data])
        b = best_interval(x, y)
        if b:
            results.append((b[0], i, b))
    results.sort(key=lambda t: -t[0])
    factors = []
    print("\nMetrics that best separate smelly methods:")
    for _, i, (s, lo, hi, rate, cnt) in results[:6]:
        print(f"  {header[i]} in [{fmt(lo)}, {fmt(hi)}]: smelly rate {rate:.1%} "
              f"over {cnt} methods (base {y.mean():.1%})")
        if lo == hi:
            factors.append({"column": header[i], "value": fmt(lo)})
        else:
            factors.append({"column": header[i], "lo": fmt(lo), "hi": fmt(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
