import sys
import json
from ezr import Tbl, Num, csv


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def explain(path, a, b):
    tbl = Tbl(csv(path))
    d = tbl.Y()
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = d(ra), d(rb)
    win = "a" if da <= db else "b"
    w, l = (ra, rb) if win == "a" else (rb, ra)
    reasons = []
    notes = []
    # goals where the winner is better
    for y in tbl.cols.y:
        vw, vl = w[y.at], l[y.at]
        if vw == "?" or vl == "?" or vw == vl:
            continue
        better = vw > vl if y.heaven == 1 else vw < vl
        if better:
            reasons.append((y.name, ra[y.at], rb[y.at]))
            notes.append("%s: %s beats %s" % (y.name, vw, vl))
    # x columns whose difference tracks better scores across the data
    labelled = [r for r in tbl.rows if r[tbl.cols.y[0].at] != "?"]
    ys = [d(r) for r in labelled]
    cand = []
    for c in tbl.cols.x:
        if not isinstance(c, Num):
            continue
        va, vb = ra[c.at], rb[c.at]
        if va == "?" or vb == "?" or va == vb:
            continue
        pairs = [(r[c.at], y) for r, y in zip(labelled, ys) if r[c.at] != "?"]
        k = corr([p[0] for p in pairs], [p[1] for p in pairs])
        vw, vl = w[c.at], l[c.at]
        # winner's value moves in the direction that lowers distance
        helps = (vw - vl) * k < 0
        if helps:
            cand.append((abs(k) * c.dist(va, vb), c.name, va, vb, k))
    cand.sort(key=lambda t: -t[0])
    for s, name, va, vb, k in cand[:5]:
        reasons.append((name, va, vb))
        notes.append("%s: %s vs %s (%s across the data goes with %s outcomes)"
                     % (name, va, vb, "higher" if k > 0 else "lower",
                        "worse" if k > 0 else "better"))
    return win, da, db, reasons, notes


def main(path, picks=None):
    a, b = int(picks[0]), int(picks[1])
    win, da, db, reasons, notes = explain(path, a, b)
    print("Plan %s is better: distance to heaven a=%.3f, b=%.3f (lower is better)"
          % (win, da, db))
    for n in notes:
        print(" -", n)
    out = {"better": win,
           "reasons": [{"column": n, "a": x, "b": y} for n, x, y in reasons]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
