import sys
from ezr import Tbl, Tree, csv, keysort, the


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def path_cols(t, tbl, row):
    out = []
    while t.at is not None:
        out.append(t.at)
        c = tbl.cols.all[t.at]
        t = t.yes if c.holds(row[t.at], t.v) else t.no
    return out


def main():
    file = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    tbl = Tbl(csv(file))
    raw = raw_rows(file)[1:]
    names = tbl.cols.names
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    ycol = tbl.cols.y[0]

    tree = Tree(tbl, tbl.rows)
    seq = []
    pa, pb = path_cols(tree, tbl, ra), path_cols(tree, tbl, rb)
    for k in range(max(len(pa), len(pb))):
        for p in (pa, pb):
            if k < len(p) and p[k] not in seq:
                seq.append(p[k])
    xats = [c.at for c in tbl.cols.x]
    chosen = [at for at in seq if at in xats and ra[at] != rb[at]]

    if not chosen:
        def eff(at):
            vals = [r[at] for r in tbl.rows if isinstance(r[at], (int, float))]
            if not vals:
                return 0
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) ** .5
            try:
                return abs(ra[at] - rb[at]) / (sd + 1e-32)
            except TypeError:
                return 0
        diff = [at for at in xats if ra[at] != rb[at]]
        chosen = keysort(diff, lambda at: -eff(at))[:3]
    chosen = chosen[:4]

    print("Row a (%d): bill %s, distance to ideal %.3f" % (ia, raw[ia][ycol.at], da))
    print("Row b (%d): bill %s, distance to ideal %.3f" % (ib, raw[ib][ycol.at], db))
    print("Launch config %s: its training bill (%s) is lower." % (
        better, ycol.name))
    print("Settings that differ and that the data's cost tree splits on:")
    for at in chosen:
        print("  %s: a=%s b=%s" % (names[at], raw[ia][at], raw[ib][at]))

    reasons = [{"column": names[at], "a": raw[ia][at], "b": raw[ib][at]}
               for at in chosen]
    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
