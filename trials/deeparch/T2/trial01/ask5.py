import sys
import json
import math

from ask1 import load
from ask2 import num, GOAL


def points_for(vals, maxp=12):
    d = sorted(set(vals))
    if len(d) <= maxp:
        return d
    pts = []
    for q in range(maxp):
        pts.append(d[int(q * (len(d) - 1) / (maxp - 1))])
    return sorted(set(pts))


def tstat(inside, outside):
    ni, no = len(inside), len(outside)
    if ni < 2 or no < 2:
        return 0.0
    mi = sum(inside) / ni
    mo = sum(outside) / no
    vi = sum((x - mi) ** 2 for x in inside) / (ni - 1)
    vo = sum((x - mo) ** 2 for x in outside) / (no - 1)
    se = math.sqrt(vi / ni + vo / no)
    if se == 0:
        return 0.0
    return (mi - mo) / se


def analyse(header, rows):
    gi = header.index(GOAL)
    feats = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    data = []
    for r in rows:
        if len(r) <= gi:
            continue
        y = num(r[gi])
        if y is None:
            continue
        data.append((r, y))
    n = len(data)
    results = []
    if n < 20:
        return results, data
    minin = max(5, int(0.03 * n))
    for j in feats:
        pairs = []
        for r, y in data:
            v = num(r[j]) if len(r) > j else None
            if v is not None:
                pairs.append((v, y))
        if len(pairs) < 20:
            continue
        pts = points_for([v for v, _ in pairs])
        if len(pts) < 2:
            continue
        best = None
        for a in range(len(pts)):
            for b in range(a, len(pts)):
                if a == 0 and b == len(pts) - 1:
                    continue
                lo, hi = pts[a], pts[b]
                ins = [y for v, y in pairs if lo <= v <= hi]
                out = [y for v, y in pairs if not (lo <= v <= hi)]
                if len(ins) < minin or len(out) < minin:
                    continue
                t = tstat(ins, out)
                if best is None or t > best[0]:
                    best = (t, lo, hi, len(ins),
                            sum(ins) / len(ins), sum(out) / len(out))
        if best and best[0] > 3:
            results.append((best[0], header[j], best[1], best[2],
                            best[3], best[4], best[5]))
    results.sort(key=lambda r: -r[0])
    return results, data


def fmt(x):
    return ("%d" % x) if x == int(x) else ("%g" % x)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    results, data = analyse(header, rows)
    factors = []
    ys = sorted(y for _, y in data)
    if ys:
        print("Rows with valid bill: %d, median %g, max %g"
              % (len(ys), ys[len(ys) // 2], ys[-1]))
    print("Settings associated with a higher training bill:")
    for t, name, lo, hi, cnt, mi, mo in results[:6]:
        if lo == hi:
            factors.append({"column": name, "value": lo})
            desc = "%s = %s" % (name, fmt(lo))
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            desc = "%s in [%s, %s]" % (name, fmt(lo), fmt(hi))
        print("%s: %d runs, mean bill %.4g vs %.4g elsewhere (t=%.1f)"
              % (desc, cnt, mi, mo, t))
    if not factors:
        print("No knob clearly separates expensive runs.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
