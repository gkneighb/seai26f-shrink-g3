import sys
import json
from ezr import Tbl, csv, show


def load(path):
    return Tbl(csv(path))


def strangeness(tbl, only=None, k=5, cap=800):
    ys = tbl.cols.y
    known = [i for i, r in enumerate(tbl.rows)
             if all(r[y.at] != "?" for y in ys)]
    if len(known) > cap:
        step = len(known) / float(cap)
        pool = [known[int(j * step)] for j in range(cap)]
    else:
        pool = known
    sds = [(y.div() or 1.0) for y in ys]
    cands = known if only is None else [i for i in known if i in only]
    out = []
    for i in cands:
        row = tbl.rows[i]
        ds = sorted(((tbl.distx(row, tbl.rows[j]), j)
                     for j in pool if j != i), key=lambda p: p[0])[:k]
        if not ds:
            continue
        tot = 0.0
        for y, sd in zip(ys, sds):
            num = den = 0.0
            for d, j in ds:
                w = 1.0 / (d + 1e-3)
                num += w * tbl.rows[j][y.at]
                den += w
            tot += abs(row[y.at] - num / den) / sd
        out.append((tot / len(ys), i))
    out.sort(key=lambda p: (-p[0], p[1]))
    return out


def main(argv):
    tbl = load(argv[1])
    only = set(int(a) for a in argv[2:]) if len(argv) > 2 else None
    scored = strangeness(tbl, only)
    top = scored[:5]
    names = [y.name for y in tbl.cols.y]
    print("Strangest plans (goals %s differ most from what similar plans show):"
          % ", ".join(names))
    for s, i in top:
        r = tbl.rows[i]
        print("row %d  strangeness=%s  %s" % (
            i, show(s), " ".join("%s=%s" % (y.name, show(r[y.at]))
                                 for y in tbl.cols.y)))
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
