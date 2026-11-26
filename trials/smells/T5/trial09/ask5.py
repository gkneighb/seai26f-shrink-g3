import sys, json
from ezr import csv, Tbl, Num, Sym, least


def analyse(path):
    data = list(csv(path))
    tbl = Tbl(data)
    rows = tbl.rows
    names = tbl.cols.names
    lm, fe = names.index("Is_LM+"), names.index("Is_FE+")
    Y = lambda r: 1 if (r[lm] == 1 or r[fe] == 1) else 0
    base = sum(Y(r) for r in rows) / max(1, len(rows))
    print("rows=%d smelly rate=%.3f" % (len(rows), base))
    found = []
    for c in tbl.cols.x:
        best = least()
        try:
            tbl.cuts(rows, c, Y, Num, best)
        except Exception:
            continue
        b = best()
        if not b:
            continue
        v = b[2]
        yes, no = tbl.divide([r for r in rows if r[c.at] != "?"], c, v)
        if not yes or not no:
            continue
        ry = sum(Y(r) for r in yes) / len(yes)
        rn = sum(Y(r) for r in no) / len(no)
        found.append((b[0], c, v, yes, no, ry, rn))
    found.sort(key=lambda t: t[0])
    out = []
    for val, c, v, yes, no, ry, rn in found[:6]:
        side_yes = ry >= rn
        side = yes if side_yes else no
        rate = ry if side_yes else rn
        other = rn if side_yes else ry
        if isinstance(c, Sym):
            if side_yes:
                f = {"column": c.name, "value": v}
                desc = "%s == %s" % (c.name, v)
            else:
                # not-equal side: fall back to the equality value
                f = {"column": c.name, "value": v}
                desc = "%s == %s" % (c.name, v)
        else:
            vals = [r[c.at] for r in side]
            if side_yes:
                f = {"column": c.name, "lo": min(vals), "hi": v}
                desc = "%s <= %s" % (c.name, v)
            else:
                f = {"column": c.name, "lo": min(vals), "hi": max(vals)}
                desc = "%s > %s" % (c.name, v)
        print("%-45s smell rate %.3f vs %.3f elsewhere (n=%d)" %
              (desc, rate, other, len(side)))
        out.append(f)
    return out


def main():
    out = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
