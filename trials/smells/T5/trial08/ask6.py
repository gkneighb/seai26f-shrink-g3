import sys, re, json
from ezr import Tbl, csv, Num


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def quote(s):
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", s):
        try:
            return json.loads(s)
        except Exception:
            return s
    return s


def main(file, a, b):
    tbl = Tbl(csv(file))
    raw = raw_rows(file)
    names = raw[0]
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    # rank x columns by how far apart the two rows are
    scored = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        if ra[c.at] != rb[c.at]:
            scored.append((d, c))
    scored.sort(key=lambda p: -p[0])
    top = scored[:5]
    print("Row a (%d): distance to heaven %.3f" % (a, da))
    print("Row b (%d): distance to heaven %.3f" % (b, db))
    print("Row %s is the smellier one (higher Is_LM+/Is_FE+ is the goal)." % better)
    print("Goals: Is_LM+ a=%s b=%s ; Is_FE+ a=%s b=%s" % (
        raw[1 + a][-2], raw[1 + b][-2], raw[1 + a][-1], raw[1 + b][-1]))
    print("Columns that differ most between the two methods:")
    reasons = []
    for d, c in top:
        va, vb = raw[1 + a][c.at], raw[1 + b][c.at]
        print("  %s: a=%s b=%s (gap %.2f)" % (c.name, va, vb, d))
        reasons.append({"column": c.name, "a": quote(va), "b": quote(vb)})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
