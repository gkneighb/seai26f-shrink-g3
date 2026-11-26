import sys
from ezr import Tbl, thing


def read(file):
    raws = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                raws.append([s.strip() for s in l.split(",")])
    return raws


def explain(file, ia, ib, top=5):
    raws = read(file)
    header, body = raws[0], raws[1:]
    rows = [[thing(s) for s in r] for r in body]
    tbl = Tbl([header] + rows)
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    diffs = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        diffs.append((c.dist(va, vb), c))
    diffs.sort(key=lambda p: -p[0])
    reasons = []
    for _, c in diffs[:top]:
        reasons.append({"column": c.name,
                        "a": body[ia][c.at],
                        "b": body[ib][c.at]})
    ynames = [y.name for y in tbl.cols.y]
    print("Row a (%d): distance to heaven %.3f; row b (%d): %.3f (lower is better)."
          % (ia, da, ib, db))
    for y in tbl.cols.y:
        print("  %s: a=%s b=%s" % (y.name, body[ia][y.at], body[ib][y.at]))
    print("Row %s is the more smelly method (goals: %s)." % (better, ", ".join(ynames)))
    print("Features that differ most between the two methods:")
    for r in reasons:
        print("  %s: a=%s b=%s" % (r["column"], r["a"], r["b"]))
    print("Act on these: reduce size, complexity, coupling and foreign-data "
          "access in the flagged method.")
    return {"better": better, "reasons": reasons}


def main():
    import json
    file = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    out = explain(file, ia, ib)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
