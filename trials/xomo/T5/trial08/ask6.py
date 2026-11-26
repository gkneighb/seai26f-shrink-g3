import sys, json
from ezr import Tbl, csv, the


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def analyse(file, ia, ib):
    raw = raw_rows(file)
    header, body = raw[0], raw[1:]
    tbl = Tbl(csv(file))
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    reasons = []
    notes = []
    # goals: where the winner is closer to heaven
    for y in tbl.cols.y:
        ga = abs(y.norm(ra[y.at]) - y.heaven)
        gb = abs(y.norm(rb[y.at]) - y.heaven)
        gw, gl = (ga, gb) if better == "a" else (gb, ga)
        if gw < gl:
            reasons.append({"column": y.name, "a": body[ia][y.at],
                            "b": body[ib][y.at]})
            notes.append("%s is lower (better) for plan %s: %s vs %s"
                         % (y.name, better.upper(),
                            body[ia if better == "a" else ib][y.at],
                            body[ib if better == "a" else ia][y.at]))
        elif gw > gl:
            notes.append("Trade-off: %s is worse for plan %s (%s vs %s)"
                         % (y.name, better.upper(),
                            body[ia if better == "a" else ib][y.at],
                            body[ib if better == "a" else ia][y.at]))
    # inputs that differ most
    diffs = []
    for c in tbl.cols.x:
        if ra[c.at] != rb[c.at]:
            diffs.append((c.dist(ra[c.at], rb[c.at]), c))
    diffs.sort(key=lambda t: -t[0])
    for d, c in diffs[:3]:
        reasons.append({"column": c.name, "a": body[ia][c.at],
                        "b": body[ib][c.at]})
        notes.append("Input %s differs most: plan A=%s, plan B=%s"
                     % (c.name, body[ia][c.at], body[ib][c.at]))
    return better, da, db, notes, reasons


def main():
    file = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    better, da, db, notes, reasons = analyse(file, ia, ib)
    print("Distance to heaven (0 = best): plan A = %.3f, plan B = %.3f"
          % (da, db))
    if better == "a":
        print("The data supports backing plan A over plan B.")
    else:
        print("The data does NOT support plan A: plan B scores better.")
    for n in notes:
        print("-", n)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
