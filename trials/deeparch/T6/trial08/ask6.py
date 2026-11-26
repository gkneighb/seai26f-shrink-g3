import sys, json
from math import sqrt
from ezr import Tbl, csv


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def mean(t):
    return sum(t) / len(t)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    rows = tbl.rows
    a, b = int(picks[0]), int(picks[1])
    ra, rb = rows[a], rows[b]
    ya, yb = ra[goal.at], rb[goal.at]
    inf = float("inf")
    ca = ya if num(ya) else inf
    cb = yb if num(yb) else inf
    win = "a" if ca <= cb else "b"
    wr, lr = (ra, rb) if win == "a" else (rb, ra)
    print("Row a (%d): %s = %s" % (a, goal.name, ya))
    print("Row b (%d): %s = %s" % (b, goal.name, yb))
    print("Launch row %s: it has the lower bill." % win)
    known = [r for r in rows if num(r[goal.at])]
    ys = [r[goal.at] for r in known]
    sd = sqrt(sum((y - mean(ys)) ** 2 for y in ys) / max(1, len(ys) - 1)) if len(ys) > 1 else 1
    sd = sd or 1.0
    scored = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        w, l = wr[c.at], lr[c.at]
        if "?" in (w, l):
            continue
        if num(w) and num(l):
            mid = (w + l) / 2
            if w < l:
                gw = [r[goal.at] for r in known if num(r[c.at]) and r[c.at] <= mid]
                gl = [r[goal.at] for r in known if num(r[c.at]) and r[c.at] > mid]
            else:
                gw = [r[goal.at] for r in known if num(r[c.at]) and r[c.at] > mid]
                gl = [r[goal.at] for r in known if num(r[c.at]) and r[c.at] <= mid]
        else:
            gw = [r[goal.at] for r in known if r[c.at] == w]
            gl = [r[goal.at] for r in known if r[c.at] == l]
        if len(gw) < 2 or len(gl) < 2:
            continue
        eff = (mean(gl) - mean(gw)) / sd
        scored.append((eff, c, mean(gw), mean(gl)))
    good = sorted([s for s in scored if s[0] > 0], key=lambda s: -s[0])[:4]
    if not good:
        diffs = [(abs(tbl.cols.all[c.at].dist(ra[c.at], rb[c.at])), c)
                 for c in tbl.cols.x if ra[c.at] != rb[c.at]]
        diffs.sort(key=lambda t: -t[0])
        good = [(0, c, None, None) for _, c in diffs[:3]]
    reasons = []
    for eff, c, mw, ml in good:
        print("- %s: a=%s, b=%s" % (c.name, ra[c.at], rb[c.at]))
        if mw is not None:
            print("    configs like the winner's value average a bill of %.4g vs %.4g for the other's"
                  % (mw, ml))
        reasons.append({"column": c.name, "a": ra[c.at], "b": rb[c.at]})
    print("RESULT " + json.dumps({"better": win, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
