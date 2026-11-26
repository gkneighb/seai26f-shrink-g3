import sys
from ezr import Tbl, csv, the


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[0], out[1:]


def analyse(file, a, b):
    tbl = Tbl(csv(file))
    _, raw = raw_rows(file)
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    print("Row a (row %d): distance to heaven %.3f" % (a, da))
    print("Row b (row %d): distance to heaven %.3f" % (b, db))
    if better == "a":
        print("The data supports backing plan A (row %d) over plan B." % a)
    else:
        print("Caution: the data favours plan B (row %d), not plan A." % b)
    print("Lower distance to heaven means better across all goals together.\n")

    reasons = []
    print("Goal comparison (lower is better):")
    for y in tbl.cols.y:
        va, vb = ra[y.at], rb[y.at]
        na, nb = y.norm(va), y.norm(vb)
        wins = (na <= nb) if better == "a" else (nb <= na)
        tag = "favours winner" if wins and na != nb else (
            "tie" if na == nb else "favours loser")
        print("  %-10s a=%s b=%s (%s)" % (y.name, raw[a][y.at], raw[b][y.at], tag))
        if wins and na != nb:
            reasons.append((abs(na - nb), y))
    reasons.sort(key=lambda t: -t[0])
    chosen = [y for _, y in reasons]

    print("\nBiggest differences in project drivers:")
    diffs = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        if d > 0:
            diffs.append((d, c))
    diffs.sort(key=lambda t: -t[0])
    for d, c in diffs[:3]:
        print("  %-6s a=%s b=%s (gap %.2f)" % (c.name, raw[a][c.at], raw[b][c.at], d))
        chosen.append(c)

    out = [{"column": c.name, "a": raw[a][c.at], "b": raw[b][c.at]}
           for c in chosen]
    return better, out


def main(argv):
    import json
    file = argv[1]
    a = int(argv[2]) if len(argv) > 2 else 0
    b = int(argv[3]) if len(argv) > 3 else 1
    better, reasons = analyse(file, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
