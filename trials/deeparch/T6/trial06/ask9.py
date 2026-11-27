import sys, json
from ezr import Tbl, Tree, csv


def strange(path, folds=5):
    t = Tbl(csv(path))
    at = t.cols.y[0].at
    rows = t.rows
    known = [k for k, r in enumerate(rows) if r[at] != "?"]
    res = {}
    for f in range(folds):
        test = [k for i, k in enumerate(known) if i % folds == f]
        train = [rows[k] for i, k in enumerate(known) if i % folds != f]
        if not train or not test:
            continue
        lt = t.clone(train)
        tree = Tree(lt, train, Y=lambda r: r[at])
        for k in test:
            res[k] = abs(rows[k][at] - tree.leaf(lt, rows[k]))
    order = sorted(res, key=lambda k: (-res[k], k))
    return t, at, res, order[:5]


def main(path, picks=None):
    t, at, res, top = strange(path)
    print("Runs whose bill is least explained by their settings "
          "(largest out-of-fold prediction error):")
    for k in top:
        print("row", k, "bill", t.rows[k][at], "error %.4g" % res[k])
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
