import sys
import json
import math

from ask1 import load, parse_goal
from ask2 import to_float, GOAL


def tstat(inside, outside_sum, outside_sq, n, total_sum, total_sq):
    n1 = len(inside)
    n2 = n - n1
    if n1 < 5 or n2 < 5:
        return None
    s1 = sum(inside)
    q1 = sum(v * v for v in inside)
    s2 = total_sum - s1
    q2 = total_sq - q1
    m1, m2 = s1 / n1, s2 / n2
    v1 = max(q1 / n1 - m1 * m1, 0.0)
    v2 = max(q2 / n2 - m2 * m2, 0.0)
    se = math.sqrt(v1 / n1 + v2 / n2) or 1e-12
    return (m1 - m2) / se, m1, m2


def analyze(header, rows):
    goals = parse_goal(header, rows)
    ys = [y for _, y in goals]
    n = len(ys)
    results = []
    if n < 10:
        return results, goals
    ts = sum(ys)
    tq = sum(y * y for y in ys)
    for j, h in enumerate(header):
        if h == GOAL or h.endswith("X"):
            continue
        pts = []
        for i, y in goals:
            v = to_float(rows[i][j]) if j < len(rows[i]) else None
            if v is not None:
                pts.append((v, y))
        if len(pts) < 10:
            continue
        pn = len(pts)
        ptot = sum(y for _, y in pts)
        ptq = sum(y * y for _, y in pts)
        uniq = sorted(set(v for v, _ in pts))
        if len(uniq) < 2:
            continue
        best = None
        if len(uniq) <= 8:
            for u in uniq:
                inside = [y for v, y in pts if v == u]
                r = tstat(inside, 0, 0, pn, ptot, ptq)
                if r and (best is None or r[0] > best[0]):
                    best = (r[0], {"column": h, "value": u}, r[1], r[2])
        else:
            vs = sorted(v for v, _ in pts)
            edges = sorted(set(vs[min(pn - 1, int(pn * k / 10.0))] for k in range(0, 10)) | {vs[-1]})
            for a in range(len(edges)):
                for b in range(a, len(edges)):
                    lo, hi = edges[a], edges[b]
                    if a == 0 and b == len(edges) - 1:
                        continue
                    inside = [y for v, y in pts if lo <= v <= hi]
                    r = tstat(inside, 0, 0, pn, ptot, ptq)
                    if r and (best is None or r[0] > best[0]):
                        best = (r[0], {"column": h, "lo": lo, "hi": hi}, r[1], r[2])
        if best and best[0] > 2.5:
            results.append(best)
    results.sort(key=lambda t: -t[0])
    return results, goals


def fmt(f):
    if "value" in f:
        return "%s = %s" % (f["column"], f["value"])
    return "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])


def main():
    path = sys.argv[1]
    header, rows = load(path)
    results, goals = analyze(header, rows)
    print("Knobs whose settings are associated with a higher training bill:")
    factors = []
    for t, f, m1, m2 in results[:6]:
        print("  %s: mean bill %.4f inside vs %.4f outside (t=%.1f)"
              % (fmt(f), m1, m2, t))
        factors.append(f)
    if not factors:
        print("  no clear single-knob drivers found")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
