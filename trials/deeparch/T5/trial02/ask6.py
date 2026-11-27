import sys, json
from ezr import Tbl, csv, Sym


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def path_cols(tbl, tree, row_a, row_b):
    """Columns tested on the tree paths of the two rows where they differ."""
    found = []

    def follow(t, row, other):
        while t.at is not None:
            c = tbl.cols.all[t.at]
            if row[t.at] != other[t.at] and c.name not in found:
                found.append(c.name)
            t = t.yes if c.holds(row[t.at], t.v) else t.no

    follow(tree, row_a, row_b)
    follow(tree, row_b, row_a)
    return found


def main(argv):
    file = argv[1]
    a, b = int(argv[2]), int(argv[3])
    raw = raw_rows(file)
    header, rraw = raw[0], raw[1:]
    tbl = Tbl(csv(file))
    rows = tbl.rows
    ra, rb = rows[a], rows[b]
    ya, yb = tbl.disty(ra), tbl.disty(rb)
    better = "a" if ya <= yb else "b"
    gname = tbl.cols.y[0].name
    gat = tbl.cols.y[0].at

    from ezr import Tree
    tree = Tree(tbl, rows)
    names = path_cols(tbl, tree, ra, rb)
    xnames = {c.name: c.at for c in tbl.cols.x}
    names = [n for n in names if n in xnames]
    if not names:
        names = [c.name for c in tbl.cols.x if ra[c.at] != rb[c.at]]

    print("Comparing row %d (a) with row %d (b)" % (a, b))
    print("%s: a=%s b=%s (lower is cheaper)" % (gname, rraw[a][gat], rraw[b][gat]))
    print("Distance to heaven: a=%.3f b=%.3f" % (ya, yb))
    print("Launch config %s: it has the lower training bill." % better)
    print("Settings that differ and that the data's tree splits on:")
    reasons = []
    for n in names:
        at = xnames[n]
        print("  %s: a=%s b=%s" % (n, rraw[a][at], rraw[b][at]))
        reasons.append({"column": n, "a": rraw[a][at], "b": rraw[b][at]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
