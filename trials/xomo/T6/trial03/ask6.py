import sys
import json
from ezr import Tbl, csv, show


def load(path):
    return Tbl(csv(path))


def d2h(tbl, r):
    if any(r[y.at] == "?" for y in tbl.cols.y):
        return float("inf")
    return tbl.disty(r)


def explain(tbl, ia, ib):
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = d2h(tbl, ra), d2h(tbl, rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    reasons = []
    # goals where the winner is actually better (lower is better)
    goal = []
    for y in tbl.cols.y:
        w, l = win[y.at], lose[y.at]
        if w == "?" or l == "?" or w == l:
            continue
        better_here = (w < l) if y.heaven == 0 else (w > l)
        if better_here:
            goal.append((abs(y.norm(w) - y.norm(l)), y))
    goal.sort(key=lambda p: -p[0])
    for _, y in goal:
        reasons.append(y)
    # inputs that differ most
    xs = []
    for c in tbl.cols.x:
        if ra[c.at] == rb[c.at]:
            continue
        xs.append((c.dist(ra[c.at], rb[c.at]), c))
    xs.sort(key=lambda p: -p[0])
    for _, c in xs[:5]:
        reasons.append(c)
    return better, da, db, reasons, goal


def main(argv):
    tbl = load(argv[1])
    ia = int(argv[2]) if len(argv) > 2 else 0
    ib = int(argv[3]) if len(argv) > 3 else 1
    better, da, db, reasons, goal = explain(tbl, ia, ib)
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    name = {"a": "plan A (row %d)" % ia, "b": "plan B (row %d)" % ib}
    other = "b" if better == "a" else "a"
    print("Recommendation: %s is better than %s." % (name[better], name[other]))
    print("Distance to heaven (0 = ideal, over %s): A=%s, B=%s"
          % (", ".join(y.name for y in tbl.cols.y), show(da), show(db)))
    print("Reasons:")
    ng = len(goal)
    for k, c in enumerate(reasons):
        va, vb = ra[c.at], rb[c.at]
        if k < ng:
            print("  - Outcome %s: A=%s, B=%s; the %s plan is lower, which is better."
                  % (c.name, show(va), show(vb), better.upper()))
        else:
            print("  - Input %s differs: A=%s, B=%s." % (c.name, show(va), show(vb)))
    out = [{"column": c.name, "a": ra[c.at], "b": rb[c.at]} for c in reasons]
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main(sys.argv)
