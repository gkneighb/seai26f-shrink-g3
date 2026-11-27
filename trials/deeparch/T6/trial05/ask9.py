import sys, json
from ezr import csv, Tbl
from ask2 import predict


def main(argv):
    tbl = Tbl(csv(argv[0]))
    y = tbl.cols.y[0]
    ok = [i for i, r in enumerate(tbl.rows) if r[y.at] != "?"]
    if len(argv) > 1:
        want = {int(a) for a in argv[1:]}
        cand = [i for i in ok if i in want]
    else:
        cand = ok
    res = []
    for i in cand:
        train = [tbl.rows[j] for j in ok if j != i]
        p = predict(tbl, train, tbl.rows[i])[y.name]
        a = tbl.rows[i][y.at]
        res.append((abs(a - p), i, a, p))
    res.sort(key=lambda t: (-t[0], t[1]))
    top = res[:5]
    print("Runs whose bill is least explained by their settings "
          "(leave-one-out nearest-neighbour prediction vs actual bill):")
    for d, i, a, p in top:
        print("row %d: bill=%.4g, expected from settings=%.4g, gap=%.4g"
              % (i, a, p, d))
    print("RESULT " + json.dumps({"strange": [t[1] for t in top]}))


if __name__ == "__main__":
    main(sys.argv[1:])
