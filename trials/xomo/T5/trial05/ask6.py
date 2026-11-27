import sys
from ezr import Tbl, csv, Num, Sym


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def explain(file, a, b):
    t = Tbl(csv(file))
    raw = raw_rows(file)[1:]
    ra, rb = t.rows[a], t.rows[b]
    da, db = t.disty(ra), t.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    names = t.cols.names
    reasons = []

    # goals: where the winner is closer to heaven
    gl = []
    for y in t.cols.y:
        gw = abs(y.norm(win[y.at]) - y.heaven)
        gk = abs(y.norm(lose[y.at]) - y.heaven)
        gl.append((gk - gw, y))
    gl.sort(key=lambda p: -p[0])
    for gain, y in gl:
        if gain > 0:
            reasons.append(y)

    # x columns that differ, largest gap first
    xs = []
    for c in t.cols.x:
        if ra[c.at] != rb[c.at]:
            xs.append((c.dist(ra[c.at], rb[c.at]), c))
    xs.sort(key=lambda p: -p[0])
    xcols = [c for _, c in xs[:3]]

    print("Plan %s is preferred over plan %s." % (better, "b" if better == "a" else "a"))
    print("Distance to heaven (0 = best): plan a = %.3f, plan b = %.3f."
          % (da, db))
    print("Goal reasons (lower is better):")
    out = []
    for y in reasons:
        wv, lv = raw[a if better == "a" else b][y.at], raw[b if better == "a" else a][y.at]
        print("  %s: plan %s has %s versus %s for the other plan."
              % (y.name, better, wv, lv))
    print("Main differing project factors:")
    for c in xcols:
        print("  %s: plan a = %s, plan b = %s" % (c.name, raw[a][c.at], raw[b][c.at]))
    for c in list(reasons) + xcols:
        out.append({"column": names[c.at], "a": raw[a][c.at], "b": raw[b][c.at]})
    return better, out


def main():
    import json
    file = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, reasons = explain(file, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
