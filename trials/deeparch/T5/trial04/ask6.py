import sys, json
from ezr import Tbl, Tree, csv, thing


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def path_nodes(t, tbl, row):
    nodes = []
    while t.at is not None:
        c = tbl.cols.all[t.at]
        nodes.append((t.at, t.v, c.holds(row[t.at], t.v)))
        t = t.yes if c.holds(row[t.at], t.v) else t.no
    return nodes


def explain(file, ia, ib):
    raw = raw_rows(file)
    names = raw[0]
    rawrows = raw[1:]
    tbl = Tbl(csv(file))
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    g = tbl.cols.y[0]
    print("Row a (%d): bill %s, distance to heaven %.3f" % (ia, rawrows[ia][g.at], da))
    print("Row b (%d): bill %s, distance to heaven %.3f" % (ib, rawrows[ib][g.at], db))

    tree = Tree(tbl, tbl.rows)
    cols = []
    seen = set()
    for row in (ra, rb):
        for at, v, _ in path_nodes(tree, tbl, row):
            c = tbl.cols.all[at]
            if at in seen:
                continue
            if c.holds(ra[at], v) != c.holds(rb[at], v):
                seen.add(at)
                cols.append(at)
    if not cols:
        for c in tbl.cols.x:
            if ra[c.at] != rb[c.at] and c.at not in seen:
                seen.add(c.at)
                cols.append(c.at)
    reasons = []
    for at in cols:
        reasons.append({"column": names[at],
                        "a": rawrows[ia][at],
                        "b": rawrows[ib][at]})
    win = ia if better == "a" else ib
    lose = ib if better == "a" else ia
    print("Launch row %s (%d): it has the lower predicted bill/distance to heaven." % (better, win))
    print("Settings that separate the two, according to a tree grown on all rows:")
    for r in reasons:
        print("  %s: a=%s b=%s" % (r["column"], r["a"], r["b"]))
    return {"better": better, "reasons": reasons}


def main():
    file = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    res = explain(file, ia, ib)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
