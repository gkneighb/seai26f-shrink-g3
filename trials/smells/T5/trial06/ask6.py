import sys, json
from ezr import Tbl, csv


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def main(path, a, b, k=5):
    tbl = Tbl(csv(path))
    raw = raw_rows(path)
    names = raw[0]
    rra, rrb = raw[1 + a], raw[1 + b]
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    goals = [c for c in tbl.cols.y]
    print("Row a (%d): distance to heaven %.3f; " % (a, da) +
          ", ".join("%s=%s" % (c.name, rra[c.at]) for c in goals))
    print("Row b (%d): distance to heaven %.3f; " % (b, db) +
          ", ".join("%s=%s" % (c.name, rrb[c.at]) for c in goals))
    print("Row %s is the stronger smell case (higher goals is better)." % better)

    diffs = []
    for c in tbl.cols.x:
        if ra[c.at] == rb[c.at]:
            continue
        diffs.append((c.dist(ra[c.at], rb[c.at]), c))
    diffs.sort(key=lambda t: -t[0])
    reasons = []
    print("Features that differ most between the two methods:")
    for d, c in diffs[:k]:
        va, vb = rra[c.at], rrb[c.at]
        print("  %s: a=%s b=%s" % (c.name, va, vb))
        reasons.append({"column": c.name, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
