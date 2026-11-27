import sys, json
from math import sqrt
from ezr import Tbl, csv


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0, 1.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sqrt(sum((x - mx) ** 2 for x in xs) / (n - 1))
    sy = sqrt(sum((y - my) ** 2 for y in ys) / (n - 1))
    if sx == 0 or sy == 0:
        return 0.0, sx or 1.0
    c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / ((n - 1) * sx * sy)
    return c, sx


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    gi = names.index("Aws-theano-")
    rows = t.rows
    a, b = int(picks[0]), int(picks[1])
    ra, rb = rows[a], rows[b]
    ya, yb = ra[gi], rb[gi]
    if isnum(ya) and isnum(yb):
        better = "a" if ya <= yb else "b"
    elif isnum(ya):
        better = "a"
    elif isnum(yb):
        better = "b"
    else:
        better = "a"
    sign = 1 if better == "a" else -1  # a better => moving a->b should raise the bill
    known = [r for r in rows if isnum(r[gi])]
    cands = []
    for c in t.cols.x:
        ci = c.at
        va, vb = ra[ci], rb[ci]
        if va == vb:
            continue
        if isnum(va) and isnum(vb):
            pts = [(r[ci], r[gi]) for r in known if isnum(r[ci])]
            r_, s = corr([p[0] for p in pts], [p[1] for p in pts])
            delta = (vb - va) / s * r_  # predicted bill change a->b, in sd units
            cands.append((delta * sign, abs(delta), names[ci], va, vb))
        else:
            cands.append((0.0, 0.0, names[ci], va, vb))
    supporting = sorted([c for c in cands if c[0] > 0], key=lambda c: -c[0])
    chosen = supporting[:4]
    if not chosen:
        chosen = sorted(cands, key=lambda c: -c[1])[:3]
    print("Row %d bill: %s ; row %d bill: %s" % (a, ya, b, yb))
    print("Launch row %s: it has the lower bill." % (a if better == "a" else b))
    print("Settings that explain the difference (a = row %d, b = row %d):" % (a, b))
    reasons = []
    for sc, _, n, va, vb in chosen:
        print("  %s: a=%s b=%s" % (n, va, vb))
        reasons.append({"column": n, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
