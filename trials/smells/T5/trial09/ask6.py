import sys
from ezr import Tbl, csv, thing


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def cell(raw):
    v = thing(raw)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and str(v) == raw:
        return v
    return raw


def main(path, a, b):
    raw = raw_rows(path)
    names, body = raw[0], raw[1:]
    tbl = Tbl(csv(path))
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    goals = [c for c in tbl.cols.y]
    print("Row a=%d disty=%.3f, row b=%d disty=%.3f (lower is better)" % (a, da, b, db))
    for g in goals:
        print("  %s: a=%s b=%s" % (g.name, body[a][g.at], body[b][g.at]))
    print("Row %s is the smellier one (closer to the goals)." % better)
    diffs = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        if body[a][c.at] != body[b][c.at]:
            diffs.append((d, c))
    diffs.sort(key=lambda p: -p[0])
    reasons = []
    print("Columns that differ most between the two methods:")
    for d, c in diffs[:5]:
        va, vb = body[a][c.at], body[b][c.at]
        print("  %s: a=%s b=%s (gap %.2f)" % (c.name, va, vb, d))
        reasons.append({"column": c.name, "a": cell(va), "b": cell(vb)})
    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
