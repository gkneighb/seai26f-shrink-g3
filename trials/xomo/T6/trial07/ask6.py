import sys, json
from ezr import Tbl, csv, Num


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx <= 0 or sy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) ** 0.5


def support(tbl, c, rb, rw, dys):
    """Strength with which column c's value in the better row rb,
    versus the worse row rw, is associated with lower distance."""
    vb, vw = rb[c.at], rw[c.at]
    if vb == vw or vb == "?" or vw == "?":
        return 0.0
    pairs = [(r[c.at], d) for r, d in zip(tbl.rows, dys) if r[c.at] != "?"]
    if isinstance(c, Num) and isnum(vb) and isnum(vw):
        ps = [(x, d) for x, d in pairs if isnum(x)]
        r = corr([x for x, _ in ps], [d for _, d in ps])
        gap = abs(c.norm(vb) - c.norm(vw))
        if (vb - vw) * r < 0:
            return abs(r) * gap
        return 0.0
    mb = [d for x, d in pairs if x == vb]
    mw = [d for x, d in pairs if x == vw]
    if not mb or not mw:
        return 0.0
    return sum(mw) / len(mw) - sum(mb) / len(mb)


def analyse(path, a, b):
    tbl = Tbl(csv(path))
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    rbest, rworst = (ra, rb) if better == "a" else (rb, ra)
    dys = [tbl.disty(r) for r in tbl.rows]
    reasons = []
    for y in tbl.cols.y:
        vb, vw = rbest[y.at], rworst[y.at]
        if isnum(vb) and isnum(vw):
            win = vb < vw if y.heaven == 0 else vb > vw
            if win:
                reasons.append((y.name, ra[y.at], rb[y.at]))
    xs = []
    for c in tbl.cols.x:
        s = support(tbl, c, rbest, rworst, dys)
        if s > 0:
            xs.append((s, c.name, ra[c.at], rb[c.at]))
    xs.sort(key=lambda t: -t[0])
    for s, n, va, vb in xs[:5]:
        reasons.append((n, va, vb))
    return better, da, db, reasons


def main(path, picks=None):
    a, b = int(picks[0]), int(picks[1])
    better, da, db, reasons = analyse(path, a, b)
    win = a if better == "a" else b
    print("Plan %s (row %d) is better: distance to heaven %.4f (row %d) vs %.4f (row %d); lower is better."
          % (better.upper(), win, da, a, db, b))
    print("Reasons:")
    for n, va, vb in reasons:
        print("  %s: plan A has %s, plan B has %s" % (n, va, vb))
    out = {"better": better,
           "reasons": [{"column": n, "a": va, "b": vb} for n, va, vb in reasons]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
