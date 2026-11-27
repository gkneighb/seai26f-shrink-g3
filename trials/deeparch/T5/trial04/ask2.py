import sys, json
from ezr import Tbl, Tree, csv


def load(file):
    return Tbl(csv(file))


def is_missing(row, ys):
    return all(row[y.at] == "?" for y in ys)


def guess(tbl, targets, ys):
    tset = {id(r) for r in targets}
    train = [r for r in tbl.rows if id(r) not in tset
             and not any(r[y.at] == "?" for y in ys)]
    out = {}
    for y in ys:
        vals = [r[y.at] for r in train]
        if not vals:
            fallback = 0
            trees = None
        else:
            fallback = sum(vals) / len(vals)
            trees = Tree(tbl, train, Y=lambda r, a=y.at: r[a])
        for idx, r in targets:
            g = trees.leaf(tbl, r) if trees else fallback
            out.setdefault(idx, {})[y.name] = g
    return out


def main(argv):
    tbl = load(argv[0])
    ys = tbl.cols.y
    if len(argv) > 1:
        want = [int(a) for a in argv[1:]]
        targets = [(i, tbl.rows[i]) for i in want if 0 <= i < len(tbl.rows)]
    else:
        targets = [(i, r) for i, r in enumerate(tbl.rows) if is_missing(r, ys)]
    res = guess(tbl, [(i, r) for i, r in targets], ys) if targets else {}
    for i in sorted(res):
        for k, v in res[i].items():
            print("row %d: predicted %s = %.4f" % (i, k, v))
    print("RESULT " + json.dumps(
        {"guesses": {str(i): v for i, v in res.items()}}))


if __name__ == "__main__":
    main(sys.argv[1:])
