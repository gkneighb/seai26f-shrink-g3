import sys, json
from ezr import csv


def fnum(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def gini(p, n):
    return 2 * p * (1 - p) * n


def best_for(col, xs, ys):
    pts = [(x, y, o) for x, y, o in zip(xs, ys, col) if x is not None]
    if len(pts) < 10:
        return None
    n = len(pts)
    tot = sum(p[1] for p in pts)
    base = gini(tot / n, n)
    if base == 0:
        return None
    pts.sort(key=lambda p: p[0])
    distinct = sorted(set(p[0] for p in pts))
    if len(distinct) < 2:
        return None
    if len(distinct) > 40:
        cands = sorted(set(distinct[int(i * (len(distinct) - 1) / 40)]
                           for i in range(40)))[:-1]
    else:
        cands = distinct[:-1]
    best = None
    j = 0
    left = 0
    for c in cands:
        while j < n and pts[j][0] <= c:
            left += pts[j][1]
            j += 1
        r = n - j
        if j < 3 or r < 3:
            continue
        gl = gini(left / j, j)
        gr = gini((tot - left) / r, r)
        gain = (base - gl - gr) / base
        rl, rr = left / j, (tot - left) / r
        if best is None or gain > best[0]:
            best = (gain, c, rl, rr)
    if best is None:
        return None
    gain, c, rl, rr = best
    lo_side = rl > rr
    mn, mx = distinct[0], distinct[-1]
    above = min(d for d in distinct if d > c)
    orig = {}
    for x, y, o in pts:
        orig.setdefault(x, o)
    if len(distinct) == 2:
        v = distinct[0] if lo_side else distinct[1]
        f = {"column": None, "value": orig[v]}
    elif lo_side:
        f = {"column": None, "lo": mn, "hi": c}
    else:
        f = {"column": None, "lo": above, "hi": mx}
    return gain, f, max(rl, rr), min(rl, rr)


def analyse(path):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    data = [list(r) + ["?"] * (len(names) - len(r)) for r in data]
    gi = [i for i, n in enumerate(names) if n.endswith("+")]
    xi = [i for i, n in enumerate(names)
          if not n.endswith(("+", "-", "X"))]
    ys = []
    for r in data:
        s = sum((fnum(r[i]) or 0.0) for i in gi)
        ys.append(1 if s > 0 else 0)
    res = []
    for i in xi:
        col = [r[i] for r in data]
        xs = [fnum(v) for v in col]
        b = best_for(col, xs, ys)
        if b and b[2] > b[3]:
            gain, f, hi, lo = b
            f["column"] = names[i]
            res.append((gain, f, hi, lo))
    res.sort(key=lambda t: -t[0])
    return ys, res[:6]


def main():
    ys, top = analyse(sys.argv[1])
    n = len(ys)
    print("Smelly methods (LM+ or FE+): %d of %d (%.1f%%)"
          % (sum(ys), n, 100.0 * sum(ys) / max(n, 1)))
    print("Metrics that best separate smelly from clean methods:")
    for gain, f, hi, lo in top:
        if "value" in f:
            d = "%s == %s" % (f["column"], f["value"])
        else:
            d = "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])
        print("  %s: smelly rate %.2f inside vs %.2f outside (gain %.3f)"
              % (d, hi, lo, gain))
    print("RESULT " + json.dumps({"factors": [t[1] for t in top]}))


if __name__ == "__main__":
    main()
