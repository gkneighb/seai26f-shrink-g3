import sys, json
from ezr import csv, Tbl, Num, Sym, least


def smelly(tbl):
    ys = tbl.cols.y
    return lambda r: 1 if any(r[y.at] == 1 for y in ys) else 0


def num(v):
    return int(v) if isinstance(v, bool) else v


def analyse(path):
    tbl = Tbl(csv(path))
    Y = smelly(tbl)
    rows = tbl.rows
    base = sum(Y(r) for r in rows) / max(1, len(rows))
    print("rows=%d smelly rate=%.3f" % (len(rows), base))
    found = []
    for c in tbl.cols.x:
        best = least()
        tbl.cuts(rows, c, Y, Num, best)
        b = best()
        if not b:
            continue
        v = b[2]
        yes, no = tbl.divide([r for r in rows if r[c.at] != "?"], c, v)
        if not yes or not no:
            continue
        ry = sum(Y(r) for r in yes) / len(yes)
        rn = sum(Y(r) for r in no) / len(no)
        vals = [num(r[c.at]) for r in rows if r[c.at] != "?"]
        if isinstance(c, Sym):
            if ry < rn:
                continue
            f = {"column": c.name, "value": v}
            rate = ry
        elif ry >= rn:
            f = {"column": c.name, "lo": min(vals), "hi": num(v)}
            rate = ry
        else:
            hi_side = [num(r[c.at]) for r in no]
            f = {"column": c.name, "lo": min(hi_side), "hi": max(vals)}
            rate = rn
        found.append((b[0], rate, f))
    found.sort(key=lambda t: t[0])
    out = []
    for score, rate, f in found[:6]:
        print("%s: smell rate in range %.3f (spread %.4f)" % (f, rate, score))
        out.append(f)
    return out


def main():
    out = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
