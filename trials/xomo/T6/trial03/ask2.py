import sys
import json
from ezr import Tbl, csv, show


def load(path):
    return Tbl(csv(path))


def is_blank(tbl, r):
    return all(r[y.at] == "?" for y in tbl.cols.y)


def is_known(tbl, r):
    return all(r[y.at] != "?" for y in tbl.cols.y)


def guess(tbl, row, known, k=5):
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(known)),
                key=lambda p: p[0])[:k]
    out = {}
    for y in tbl.cols.y:
        if not ds:
            out[y.name] = 0
            continue
        num = den = 0.0
        for d, j in ds:
            w = 1.0 / (d + 1e-3)
            num += w * known[j][y.at]
            den += w
        out[y.name] = num / den
    return out


def main(argv):
    tbl = load(argv[1])
    known = [r for r in tbl.rows if is_known(tbl, r)]
    if len(argv) > 2:
        targets = [int(a) for a in argv[2:]
                   if 0 <= int(a) < len(tbl.rows)]
    else:
        targets = [i for i, r in enumerate(tbl.rows) if is_blank(tbl, r)]
    guesses = {}
    print("Guesses (k-nearest labelled plans, distance-weighted mean):")
    for i in targets:
        g = guess(tbl, tbl.rows[i], known)
        guesses[str(i)] = {k: round(v, 4) for k, v in g.items()}
        print("row %d  %s" % (i, " ".join(
            "%s=%s" % (k, show(v)) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
