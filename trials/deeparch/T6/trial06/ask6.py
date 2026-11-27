import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def effect(rows, c, at, va, vb):
    """Signed estimate of how much the column moves the bill from va to vb."""
    pts = [(r[c.at], r[at]) for r in rows if r[c.at] != "?" and r[at] != "?"]
    if len(pts) < 3:
        return 0.0
    ys = [y for _, y in pts]
    my = sum(ys) / len(ys)
    sy = sqrt(sum((y - my) ** 2 for y in ys) / len(ys)) + 1e-32
    if isnum(va) and isnum(vb):
        xs = [x for x, _ in pts if isnum(x)]
        mx = sum(xs) / len(xs)
        sx = sqrt(sum((x - mx) ** 2 for x in xs) / len(xs)) + 1e-32
        r = sum((x - mx) * (y - my) for x, y in pts if isnum(x)) / (len(xs) * sx * sy)
        return r * (vb - va) / sx
    def m(v):
        g = [y for x, y in pts if x == v]
        return (sum(g) / len(g) - my) / sy if g else 0.0
    return m(vb) - m(va)


def main(path, picks=None):
    t = Tbl(csv(path))
    y = t.cols.y[0]
    at = y.at
    rows = t.rows
    a, b = int(picks[0]), int(picks[1])
    ra, rb = rows[a], rows[b]
    ya, yb = ra[at], rb[at]
    if ya == "?" or yb == "?":
        da, db = t.disty(ra), t.disty(rb)
        better = "a" if da <= db else "b"
    else:
        better = "a" if ya <= yb else "b"
    good, bad = (ra, rb) if better == "a" else (rb, ra)
    cands = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        # effect of moving from the worse row's value to the better row's
        e = effect(rows, c, at, bad[c.at], good[c.at])
        cands.append((e, c.name, va, vb))
    helpful = sorted([z for z in cands if z[0] < 0], key=lambda z: z[0])
    top = helpful[:4]
    if not top:
        top = sorted(cands, key=lambda z: abs(z[0]), reverse=True)[:3]
    print("Row a (%d): bill %s" % (a, ya))
    print("Row b (%d): bill %s" % (b, yb))
    print("Launch row %s: it has the lower bill (%s vs %s)." % (
        better, min(ya, yb) if ya != "?" and yb != "?" else "?",
        max(ya, yb) if ya != "?" and yb != "?" else "?"))
    print("Settings that differ and that the data links to cheaper runs:")
    for e, n, va, vb in top:
        print("  %s: a=%s, b=%s (estimated effect %.3g sd of bill)" % (n, va, vb, e))
    reasons = [{"column": n, "a": va, "b": vb} for _, n, va, vb in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
