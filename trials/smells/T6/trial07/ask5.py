import sys, json
from ezr import csv, Tbl, Num, Sym, least


def smelly(t, r):
    return 1 if any(r[c.at] == 1 for c in t.cols.y) else 0


def main(path):
    t = Tbl(csv(path))
    ys = [c.at for c in t.cols.y]
    rows = [r for r in t.rows if all(r[a] != "?" for a in ys)]
    if not rows:
        print("no labelled rows")
        print("RESULT " + json.dumps({"factors": []}))
        return
    S = {id(r): smelly(t, r) for r in rows}
    Y = lambda r: S[id(r)]
    base = sum(S.values()) / len(rows)
    print("smelly rate overall: %.3f (%d of %d)" % (base, sum(S.values()), len(rows)))
    found = []
    for c in t.cols.x:
        best = least()
        try:
            t.cuts(rows, c, Y, Num, best)
        except Exception:
            continue
        b = best()
        if not b:
            continue
        v = b[2]
        known = [r for r in rows if r[c.at] != "?"]
        yes = [r for r in known if c.holds(r[c.at], v)]
        no = [r for r in known if not c.holds(r[c.at], v)]
        if not yes or not no:
            continue
        ry = sum(S[id(r)] for r in yes) / len(yes)
        rn = sum(S[id(r)] for r in no) / len(no)
        if isinstance(c, Sym):
            if ry < rn:
                continue
            f = {"column": c.name, "value": v}
            rate, n = ry, len(yes)
        else:
            vals = [r[c.at] for r in known]
            if ry >= rn:
                f = {"column": c.name, "lo": min(vals), "hi": v}
                rate, n = ry, len(yes)
            else:
                lo = min(r[c.at] for r in no)
                f = {"column": c.name, "lo": lo, "hi": max(vals)}
                rate, n = rn, len(no)
        found.append((b[0], f, rate, n))
    found.sort(key=lambda z: z[0])
    top = found[:6]
    print("Metrics that best separate smelly methods:")
    for sc, f, rate, n in top:
        print("  %s  smelly rate %.3f (n=%d, base %.3f)" % (json.dumps(f), rate, n, base))
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in top]}))


if __name__ == "__main__":
    main(sys.argv[1])
