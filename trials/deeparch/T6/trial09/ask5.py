import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def candidates(vals):
    d = sorted(set(vals))
    if len(d) <= 8:
        edges = d
    else:
        s = sorted(vals)
        edges = sorted({s[min(len(s) - 1, int(len(s) * q / 20))] for q in range(21)})
    out = []
    for i in range(len(edges)):
        for j in range(i, len(edges)):
            out.append((edges[i], edges[j]))
    return out, len(d)


def analyse(t):
    y = t.cols.y[0].at
    rows = [r for r in t.rows if r[y] != "?"]
    ys = [r[y] for r in rows]
    n = len(ys)
    mu = sum(ys) / n
    sd = sqrt(sum((v - mu) ** 2 for v in ys) / max(1, n - 1)) or 1.0
    found = []
    for c in t.cols.x:
        pairs = [(r[c.at], r[y]) for r in rows if r[c.at] != "?"]
        if not pairs:
            continue
        isnum = isinstance(c, Num)
        best = None
        if isnum:
            cands, nd = candidates([p[0] for p in pairs])
            if nd < 2:
                continue
            for lo, hi in cands:
                sel = [b for a, b in pairs if lo <= a <= hi]
                k = len(sel)
                if k < max(3, 0.05 * n) or k == len(pairs):
                    continue
                z = (sum(sel) / k - mu) / sd * sqrt(k)
                if best is None or z > best[0]:
                    best = (z, lo, hi, k)
        else:
            for v in set(p[0] for p in pairs):
                sel = [b for a, b in pairs if a == v]
                k = len(sel)
                if k < 3 or k == len(pairs):
                    continue
                z = (sum(sel) / k - mu) / sd * sqrt(k)
                if best is None or z > best[0]:
                    best = (z, v, v, k)
        if best and best[0] > 0:
            found.append((best[0], c.name, best[1], best[2], best[3], isnum))
    found.sort(key=lambda f: -f[0])
    return found[:6], mu


def main(path, picks=None):
    t = Tbl(csv(path))
    found, mu = analyse(t)
    print("Overall mean bill %.3f. Settings most associated with expensive runs:" % mu)
    facs = []
    for z, name, lo, hi, k, isnum in found:
        if lo == hi:
            facs.append({"column": name, "value": lo})
            print("  %s = %s (n=%d, score %.2f)" % (name, lo, k, z))
        else:
            facs.append({"column": name, "lo": lo, "hi": hi})
            print("  %s in [%s, %s] (n=%d, score %.2f)" % (name, lo, hi, k, z))
    print("RESULT " + json.dumps({"factors": facs}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
