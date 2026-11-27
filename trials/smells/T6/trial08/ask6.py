import sys, json
from ezr import Tbl, csv, Num


def main(path, picks=None):
    t = Tbl(csv(path))
    a, b = int(picks[0]), int(picks[1])
    ra, rb = t.rows[a], t.rows[b]
    da, db = t.disty(ra), t.disty(rb)
    better = "a" if da <= db else "b"
    names = t.cols.names
    print("Row a: d2h=%.3f LM=%s FE=%s" % (da, ra[names.index("Is_LM+")], ra[names.index("Is_FE+")]))
    print("Row b: d2h=%.3f LM=%s FE=%s" % (db, rb[names.index("Is_LM+")], rb[names.index("Is_FE+")]))
    print("Row %s is the smellier (flagged) method." % better)

    diffs = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        if va == "?" or vb == "?":
            continue
        if isinstance(c, Num):
            try:
                g = abs(c.norm(va) - c.norm(vb))
            except TypeError:
                g = 1
        else:
            g = 1
        diffs.append((g, c.at, c.name, va, vb))
    diffs.sort(key=lambda d: (-d[0], d[1]))
    reasons = []
    print("Biggest differences in the metrics (what the author can act on):")
    for g, at, name, va, vb in diffs[:5]:
        reasons.append({"column": name, "a": va, "b": vb})
        print("  %s: a=%s b=%s" % (name, va, vb))
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
