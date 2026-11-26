import sys
from ezr import Tbl, csv, show


def load(path):
    return Tbl(csv(path))


def explain(tbl, a, b, top=5):
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    gaps = []
    for c in tbl.cols.x:
        x, y = ra[c.at], rb[c.at]
        if x == y:
            continue
        gaps.append((c.dist(x, y), c, x, y))
    gaps.sort(key=lambda g: -g[0])
    reasons = [{"column": c.name, "a": x, "b": y}
               for _, c, x, y in gaps[:top]]

    goals = ", ".join("%s: a=%s b=%s" % (y.name, show(ra[y.at]), show(rb[y.at]))
                      for y in tbl.cols.y)
    print("Row %s is the smellier method (distance to heaven: a=%s, b=%s)."
          % (better, show(da), show(db)))
    print("Goals -> " + goals)
    print("Features that differ most between the two methods "
          "(act on these first):")
    for g, (d, c, x, y) in zip(range(top), gaps):
        print("  %s: a=%s b=%s (normalized gap %s)"
              % (c.name, show(x), show(y), show(d)))
    return better, reasons


def main(argv):
    tbl = load(argv[1])
    a = int(argv[2]) if len(argv) > 2 else 0
    b = int(argv[3]) if len(argv) > 3 else 1
    better, reasons = explain(tbl, a, b)
    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
