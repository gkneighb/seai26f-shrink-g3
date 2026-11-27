import csv
import json
import sys
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header):
    ins, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            ins.append(i)
    return ins, goals


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def score_rows(header, rows, k=10):
    ins, goals = roles(header)
    data = [[num(r[i]) if i < len(r) else None for i in range(len(header))] for r in rows]
    n = len(data)
    # input scaling
    spec = {}
    for c in ins:
        vals = [d[c] for d in data if d[c] is not None]
        if vals and all(isinstance(v, float) for v in vals):
            lo, hi = min(vals), max(vals)
            if hi > lo:
                spec[c] = ("n", lo, hi - lo)
        elif vals:
            spec[c] = ("s", 0, 1)
    # goal scaling (log for positive, robust)
    gt = {}
    for c in goals:
        vals = [d[c] for d in data if isinstance(d[c], float)]
        pos = bool(vals) and min(vals) > 0
        tv = [math.log(v) if pos else v for v in vals]
        med = median(tv)
        mad = median([abs(v - med) for v in tv]) * 1.4826 or (max(tv) - min(tv) if tv else 1) or 1
        gt[c] = (pos, med, mad)

    def gz(d, c):
        v = d[c]
        if not isinstance(v, float):
            return None
        pos, med, mad = gt[c]
        return ((math.log(v) if pos else v) - med) / mad

    G = [[gz(d, c) for c in goals] for d in data]

    def dist(a, b):
        s, m = 0.0, 0
        for c, (t, lo, rg) in spec.items():
            x, y = a[c], b[c]
            if x is None or y is None:
                continue
            if t == "n":
                s += ((x - y) / rg) ** 2
            else:
                s += 0.0 if x == y else 1.0
            m += 1
        return math.sqrt(s / m) if m else 1.0

    scores = []
    for i in range(n):
        ds = sorted((dist(data[i], data[j]), j) for j in range(n) if j != i)[:k]
        tot, cnt = 0.0, 0
        for gi in range(len(goals)):
            if G[i][gi] is None:
                continue
            nb = [G[j][gi] for _, j in ds if G[j][gi] is not None]
            if not nb:
                continue
            tot += abs(G[i][gi] - median(nb))
            cnt += 1
        scores.append(tot / cnt if cnt else 0.0)
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:5]
    print("Plans whose goal values (effort, months, defects, risks) differ most "
          "from those of plans with similar inputs:")
    for i in top:
        print("row %d: strangeness %.3f" % (i, scores[i]))
    for a in sys.argv[2:]:
        try:
            i = int(a)
            print("requested row %d: strangeness %.3f" % (i, scores[i]))
        except (ValueError, IndexError):
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
