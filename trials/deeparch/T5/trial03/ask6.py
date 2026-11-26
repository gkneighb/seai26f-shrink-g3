import sys, json
from ezr import Tbl, Tree, thing, the, srand, show


def load(path):
    raw = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                raw.append([s.strip() for s in l.split(",")])
    return raw


def path_cols(tree, tbl, row):
    out = []
    t = tree
    while t.at is not None:
        c = tbl.cols.all[t.at]
        out.append(t.at)
        t = t.yes if c.holds(row[t.at], t.v) else t.no
    return out


def main(argv):
    raw = load(argv[1])
    header, body = raw[0], raw[1:]
    a, b = int(argv[2]), int(argv[3])
    coerced = [header] + [[thing(s) for s in r] for r in body]
    srand(the.seed)
    tbl = Tbl(coerced)
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    goal = tbl.cols.y[0]
    gname = header[goal.at]

    tree = Tree(tbl, tbl.rows)
    cand = []
    for at in path_cols(tree, tbl, ra) + path_cols(tree, tbl, rb):
        if at not in cand and body[a][at] != body[b][at]:
            cand.append(at)
    if not cand:
        xs = [c.at for c in tbl.cols.x if body[a][c.at] != body[b][c.at]]
        cand = xs[:3]

    print("Row %d (a) vs row %d (b), goal %s (lower is cheaper)" % (a, b, gname))
    print("  a: %s = %s, distance to ideal %s" % (gname, body[a][goal.at], show(da)))
    print("  b: %s = %s, distance to ideal %s" % (gname, body[b][goal.at], show(db)))
    win = body[a] if better == "a" else body[b]
    print("Launch config %s: it has the lower bill." % better)
    reasons = []
    for at in cand:
        print("  %s: a=%s b=%s" % (header[at], body[a][at], body[b][at]))
        reasons.append({"column": header[at], "a": body[a][at], "b": body[b][at]})
    print("  %s: a=%s b=%s" % (gname, body[a][goal.at], body[b][goal.at]))
    reasons.append({"column": gname, "a": body[a][goal.at], "b": body[b][goal.at]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
