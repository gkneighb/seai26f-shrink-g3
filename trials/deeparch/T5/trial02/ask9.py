import sys
from ezr import Tbl, Tree, csv, shuffle, srand


def load(path):
    return Tbl(csv(path))


def scores(tbl, folds=5, reps=4):
    rows = tbl.rows
    ok = [i for i, r in enumerate(rows)
          if r[tbl.cols.y[0].at] != "?"]
    y = {i: tbl.disty(rows[i]) for i in ok}
    tot = {i: 0.0 for i in ok}
    cnt = {i: 0 for i in ok}
    srand(1234567891)
    for _ in range(reps):
        idx = shuffle(ok)
        for f in range(folds):
            test = idx[f::folds]
            ts = set(test)
            train = [rows[i] for i in idx if i not in ts]
            if len(train) < 6:
                continue
            t = Tree(tbl, train)
            for i in test:
                tot[i] += abs(y[i] - t.leaf(tbl, rows[i]))
                cnt[i] += 1
    return {i: tot[i] / cnt[i] for i in ok if cnt[i]}


def main(argv):
    tbl = load(argv[1])
    sc = scores(tbl)
    order = sorted(sc, key=lambda i: -sc[i])
    top = order[:5]
    names = [c.name for c in tbl.cols.all]
    print("Rows whose bill fits their settings worst "
          "(cross-validated tree residual, in normalized goal units):")
    for i in top:
        r = tbl.rows[i]
        print("row %d residual %.4f %s=%s" % (i, sc[i], names[-1], r[-1]))
    extra = [int(a) for a in argv[2:] if a.lstrip("-").isdigit()]
    for i in extra:
        if i in sc:
            print("row %d residual %.4f" % (i, sc[i]))
    print("RESULT " + __import__("json").dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
