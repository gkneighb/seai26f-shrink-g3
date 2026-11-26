import sys, json
from bisect import bisect_left, bisect_right
from ezr import Tbl, csv


def gini(p):
    return 2 * p * (1 - p)


def best_for_column(vals, n_all, pos_all):
    """vals: list of (x, smelly). Return (gain, kind, lo, hi, rate_in, n_in)."""
    vals = sorted(vals, key=lambda a: a[0])
    xs = [a[0] for a in vals]
    pre = [0]
    for _, y in vals:
        pre.append(pre[-1] + y)
    n = len(vals)
    base = pre[-1] / n
    g0 = gini(base)
    uniq = sorted(set(xs))
    if len(uniq) > 60:
        uniq = [uniq[int(i * (len(uniq) - 1) / 59)] for i in range(60)]
    best = None
    minn = max(3, int(0.01 * n))

    def consider(a, b, lo, hi):
        nonlocal best
        nin = b - a
        nout = n - nin
        if nin < minn or nout < 1:
            return
        pin = (pre[b] - pre[a]) / nin
        pout = (pre[-1] - (pre[b] - pre[a])) / nout
        if pin <= pout:
            return
        gain = g0 - (nin * gini(pin) + nout * gini(pout)) / n
        if best is None or gain > best[0]:
            best = (gain, lo, hi, pin, nin)

    for t in uniq:
        consider(bisect_left(xs, t), n, t, xs[-1])
        consider(0, bisect_right(xs, t), xs[0], t)
    if len(set(xs)) <= 12:
        for t in set(xs):
            consider(bisect_left(xs, t), bisect_right(xs, t), t, t)
    return best


def main(path, picks=None):
    t = Tbl(csv(path))
    ys = t.cols.y
    rows = [r for r in t.rows if all(r[y.at] != "?" for y in ys)]
    lab = [1 if any(r[y.at] == 1 or r[y.at] is True for y in ys) else 0
           for r in rows]
    n = len(rows)
    if n == 0:
        print("No labelled methods.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    pos = sum(lab)
    print("%d labelled methods, %d smelly (%.1f%%)" % (n, pos, 100.0 * pos / n))
    cands = []
    for c in t.cols.x:
        vals = []
        for r, l in zip(rows, lab):
            v = r[c.at]
            if v == "?" or isinstance(v, str):
                continue
            vals.append((float(v), l))
        if len(vals) < 10:
            continue
        b = best_for_column(vals, n, pos)
        if b:
            cands.append((b, c.name, len(set(a[0] for a in vals))))
    cands.sort(key=lambda a: -a[0][0])
    print("Metrics that best separate smelly methods (by Gini gain):")
    factors = []
    for (gain, lo, hi, pin, nin), name, nu in cands[:6]:
        def fmt(x):
            return int(x) if x == int(x) else round(x, 4)
        if lo == hi:
            f = {"column": name, "value": fmt(lo)}
            d = "%s == %s" % (name, fmt(lo))
        else:
            f = {"column": name, "lo": fmt(lo), "hi": fmt(hi)}
            d = "%s in [%s, %s]" % (name, fmt(lo), fmt(hi))
        factors.append(f)
        print("  %s: %d methods, %.1f%% smelly (gain %.4f)" % (d, nin, 100 * pin, gain))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
