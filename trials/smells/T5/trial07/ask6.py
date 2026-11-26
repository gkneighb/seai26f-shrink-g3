import sys
from ezr import Tbl, Num, csv, show


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def explain(path, ia, ib, k=5):
    raw = raw_rows(path)
    tbl = Tbl(csv(path))
    names = raw[0]
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    wa, wb = raw[1 + ia], raw[1 + ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"

    diffs = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        if d > 0:
            diffs.append((d, c.at))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:k]

    print("Row a (%d): distance to heaven %s" % (ia, show(da)))
    print("Row b (%d): distance to heaven %s" % (ib, show(db)))
    print("Goals (higher is better):")
    for y in tbl.cols.y:
        print("  %s: a=%s b=%s" % (y.name, wa[y.at], wb[y.at]))
    print("Row %s is the smellier one (closer to the goals)." % better)
    print("Features that differ most between the two methods:")
    reasons = []
    for d, at in top:
        print("  %s: a=%s b=%s (normalized gap %s)" % (names[at], wa[at], wb[at], show(d)))
        reasons.append({"column": names[at], "a": wa[at], "b": wb[at]})
    print("To act: reduce the values of the size/complexity/coupling "
          "features listed above toward those of the less smelly method.")
    return {"better": better, "reasons": reasons}


def main():
    import json
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    res = explain(path, ia, ib)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
