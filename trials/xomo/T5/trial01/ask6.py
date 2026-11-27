import sys
from ezr import Tbl, csv, Num, Sym, the


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def main(file, a, b):
    tbl = Tbl(csv(file))
    raw = raw_rows(file)[1:]
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    w, l = (ra, rb) if better == "a" else (rb, ra)

    print("Plan A distance to heaven (0 = best): %.3f" % da)
    print("Plan B distance to heaven (0 = best): %.3f" % db)
    if better == "a":
        print("The data supports backing plan A.")
    else:
        print("The data does NOT support plan A: plan B scores better.")

    reasons = []
    names = tbl.cols.names
    # goals first
    goal_lines = []
    for y in tbl.cols.y:
        va, vb = ra[y.at], rb[y.at]
        if va == vb:
            continue
        gw = y.norm(w[y.at])
        gl = y.norm(l[y.at])
        gap = abs(gl - gw)
        better_here = abs(gw - y.heaven) < abs(gl - y.heaven)
        goal_lines.append((gap, y, better_here))
        reasons.append({"column": y.name, "a": raw[a][y.at], "b": raw[b][y.at]})
        side = "plan " + better if better_here else "plan " + ("b" if better == "a" else "a")
        print("Goal %s: a=%s b=%s -> lower is better, favours %s" %
              (y.name, raw[a][y.at], raw[b][y.at], side))

    # x columns that differ most
    diffs = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        diffs.append((c.dist(va, vb), c))
    diffs.sort(key=lambda t: -t[0])
    for d, c in diffs[:5]:
        reasons.append({"column": c.name, "a": raw[a][c.at], "b": raw[b][c.at]})
        print("Input %s differs: a=%s b=%s (normalised gap %.2f)" %
              (c.name, raw[a][c.at], raw[b][c.at], d))

    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
