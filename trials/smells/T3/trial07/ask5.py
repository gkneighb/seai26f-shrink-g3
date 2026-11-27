import sys, csv, json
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


def gini(p):
    return 2 * p * (1 - p)


def best_split(x, y):
    m = ~np.isnan(x)
    x = x[m]
    yy = y[m]
    n = len(x)
    if n < 2:
        return None
    base = gini(yy.mean())
    uniq = np.unique(x)
    if len(uniq) < 2:
        return None
    if len(uniq) > 60:
        cands = np.unique(np.quantile(x, np.linspace(0, 1, 61)))
    else:
        cands = uniq
    best = None
    for t in cands[:-1]:
        left = x <= t
        nl = left.sum()
        nr = n - nl
        if nl == 0 or nr == 0:
            continue
        pl = yy[left].mean()
        pr = yy[~left].mean()
        gain = base - (nl / n * gini(pl) + nr / n * gini(pr))
        if best is None or gain > best[0]:
            if pr >= pl:
                lo = x[~left].min()
                hi = x.max()
                rate, cnt = pr, nr
            else:
                lo = x.min()
                hi = t
                rate, cnt = pl, nl
            best = (gain, lo, hi, rate, cnt)
    return best


def num(v):
    return int(v) if float(v).is_integer() else float(v)


def main():
    path = sys.argv[1]
    rows = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    cols = {h: np.array([to_float(r[i]) if i < len(r) else np.nan for r in data])
            for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    y = np.zeros(len(data))
    for g in goals:
        y = np.maximum(y, np.nan_to_num(cols[g]) == 1)
    print(f"Rows: {len(data)}, smelly (any goal): {int(y.sum())} ({y.mean():.1%})")
    if y.sum() == 0 or y.sum() == len(y):
        print("No variation in smell label.")
        print('RESULT {"factors": []}')
        return
    feats = [h for h in header if h[0].isupper() and h not in goals and not h.endswith("X")]
    res = []
    for h in feats:
        b = best_split(cols[h], y)
        if b and b[0] > 0:
            res.append((b[0], h, b))
    res.sort(key=lambda t: -t[0])
    factors = []
    print("Metrics that best separate smelly methods:")
    for gain, h, (g, lo, hi, rate, cnt) in res[:6]:
        print(f"  {h} in [{num(lo)}, {num(hi)}]: smelly rate {rate:.1%} over {cnt} methods (gain {g:.4f})")
        factors.append({"column": h, "lo": num(lo), "hi": num(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
