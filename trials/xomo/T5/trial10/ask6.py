import sys
from ezr import Tbl, csv, Num, show


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def analyse(path, a, b):
    raw = raw_rows(path)
    names, rawrows = raw[0], raw[1:]
    t = Tbl(csv(path))
    ra, rb = t.rows[a], t.rows[b]
    da, db = t.disty(ra), t.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    print("Row a distance to heaven (0 = best): %s" % show(da))
    print("Row b distance to heaven (0 = best): %s" % show(db))
    print("Plan %s is the better plan%s." % (
        better.upper(),
        "" if better == "a" else " (this is NOT the plan the client backs)"))

    reasons = []
    # goals: where the winner is nearer to heaven
    gs = []
    for y in t.cols.y:
        gw = abs(y.norm(win[y.at]) - y.heaven) if win[y.at] != "?" else 1
        gl = abs(y.norm(lose[y.at]) - y.heaven) if lose[y.at] != "?" else 1
        gs.append((gl - gw, y))
    gs.sort(key=lambda p: -p[0])
    for gain, y in gs:
        if gain > 0:
            reasons.append(y)
            print("- %s: a=%s, b=%s; the better plan is closer to the goal (lower is better)." % (
                y.name, rawrows[a][y.at], rawrows[b][y.at]))
    # inputs: biggest differences between the plans
    xs = []
    for c in t.cols.x:
        if ra[c.at] != rb[c.at]:
            xs.append((c.dist(ra[c.at], rb[c.at]), c))
    xs.sort(key=lambda p: -p[0])
    for d, c in xs[:3]:
        reasons.append(c)
        print("- %s differs most among the inputs: a=%s, b=%s." % (
            c.name, rawrows[a][c.at], rawrows[b][c.at]))
    if not reasons:
        reasons = [t.cols.y[0]]
    out = [{"column": c.name, "a": rawrows[a][c.at], "b": rawrows[b][c.at]}
           for c in reasons]
    return better, out


def main():
    import json
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, reasons = analyse(path, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
