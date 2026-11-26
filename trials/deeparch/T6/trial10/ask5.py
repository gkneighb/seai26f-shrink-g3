import sys, json
from math import sqrt
from ezr import Tbl, csv


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def score(ins, outs):
    if len(ins) < 3 or len(outs) < 3:
        return None
    n1, n2 = len(ins), len(outs)
    m1, m2 = sum(ins) / n1, sum(outs) / n2
    allv = ins + outs
    mu = sum(allv) / len(allv)
    sd = sqrt(sum((v - mu) ** 2 for v in allv) / (len(allv) - 1)) or 1e-9
    return (m1 - m2) / sd * sqrt(n1 * n2 / (n1 + n2)), m1, m2


def candidates(vals):
    d = sorted(set(vals))
    c = []
    for v in d if len(d) <= 12 else []:
        c.append(("value", v, v))
    if all(isnum(v) for v in d):
        if len(d) <= 12:
            ts = d
        else:
            ts = sorted(set(d[int(len(d) * q / 10)] for q in range(1, 10)))
        for t in ts:
            c.append(("range", d[0], t))
            c.append(("range", t, d[-1]))
    elif len(d) > 12:
        pass
    return c


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    gi = t.cols.y[0].at
    rows = [r for r in t.rows if isnum(r[gi])]
    results = []
    for c in t.cols.x:
        ci = c.at
        vals = [r[ci] for r in rows if r[ci] != "?"]
        best = None
        for kind, lo, hi in candidates(vals):
            ins, outs = [], []
            for r in rows:
                x = r[ci]
                if x == "?":
                    continue
                inside = (x == lo) if kind == "value" else (isnum(x) and lo <= x <= hi)
                (ins if inside else outs).append(r[gi])
            s = score(ins, outs)
            if s is None or s[0] <= 0:
                continue
            if best is None or s[0] > best[0]:
                best = (s[0], kind, lo, hi, s[1], s[2], len(ins))
        if best:
            results.append((best, names[ci]))
    results.sort(key=lambda p: -p[0][0])
    factors = []
    print("Knob settings associated with higher bills (most important first):")
    for (sc, kind, lo, hi, m1, m2, n), name in results[:6]:
        if kind == "value":
            factors.append({"column": name, "value": lo})
            print("  %s == %s: mean bill %.4g vs %.4g elsewhere (n=%d, score %.2f)" % (name, lo, m1, m2, n, sc))
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            print("  %s in [%s, %s]: mean bill %.4g vs %.4g elsewhere (n=%d, score %.2f)" % (name, lo, hi, m1, m2, n, sc))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
