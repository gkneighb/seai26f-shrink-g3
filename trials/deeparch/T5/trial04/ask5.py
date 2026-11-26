import sys
import json
from ezr import Tbl, csv


def candidates(vals):
    d = sorted(set(vals))
    if len(d) > 12:
        s = sorted(vals)
        n = len(s)
        d = sorted(set(s[min(n - 1, i * n // 10)] for i in range(10)) | {s[-1]})
    return d


def best_for_col(xs, exp, base):
    n = len(xs)
    best = None
    pts = candidates(xs)
    minn = max(3, n // 20)
    for i in range(len(pts)):
        for j in range(i, len(pts)):
            lo, hi = pts[i], pts[j]
            if lo == pts[0] and hi == pts[-1]:
                continue
            idx = [k for k in range(n) if lo <= xs[k] <= hi]
            m = len(idx)
            if m < minn:
                continue
            e = sum(exp[k] for k in idx)
            score = e - base * m
            if best is None or score > best[0]:
                best = (score, lo, hi, m, e / m)
    return best


def main(argv):
    tbl = Tbl(csv(argv[1]))
    y = tbl.cols.y[0]
    rows = [r for r in tbl.rows if r[y.at] != "?"]
    costs = sorted(r[y.at] for r in rows)
    cut = costs[int(0.8 * (len(costs) - 1))]
    exp = [1 if r[y.at] > cut else 0 for r in rows]
    base = sum(exp) / len(exp)
    print("rows %d, cost median %.4g, max %.4g, 'expensive' = cost > %.4g (%.0f%% of rows)"
          % (len(rows), costs[len(costs) // 2], costs[-1], cut, 100 * base))
    found = []
    for c in tbl.cols.x:
        xs = [r[c.at] for r in rows]
        if any(not isinstance(v, (int, float)) for v in xs):
            vals = sorted(set(map(str, xs)))
            bs = None
            for v in vals:
                idx = [k for k in range(len(xs)) if str(xs[k]) == v]
                if len(idx) < 3:
                    continue
                e = sum(exp[k] for k in idx)
                sc = e - base * len(idx)
                if bs is None or sc > bs[0]:
                    bs = (sc, v, v, len(idx), e / len(idx))
            b = bs
        else:
            b = best_for_col(xs, exp, base)
        if b and b[0] > 0:
            found.append((b[0], c.name, b))
    found.sort(key=lambda t: -t[0])
    print("Knobs most associated with expensive runs:")
    out = []
    for sc, name, b in found[:6]:
        _, lo, hi, m, p = b
        print("  %-22s %s..%s  n=%d  expensive rate %.0f%% (base %.0f%%)"
              % (name, lo, hi, m, 100 * p, 100 * base))
        if lo == hi:
            out.append({"column": name, "value": lo})
        else:
            out.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main(sys.argv)
