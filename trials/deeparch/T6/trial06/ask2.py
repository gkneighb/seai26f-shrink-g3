import sys, json
from ezr import Tbl, Tree, csv


def guess(path, picks=None):
    t = Tbl(csv(path))
    y = t.cols.y[0]
    at = y.at
    rows = t.rows
    if picks:
        targets = [int(p) for p in picks]
    else:
        targets = [k for k, r in enumerate(rows) if r[at] == "?"]
    tset = set(targets)
    labeled = [r for k, r in enumerate(rows)
               if k not in tset and r[at] != "?"]
    out = {}
    if not labeled:
        return out
    lt = t.clone(labeled)
    tree = Tree(lt, labeled, Y=lambda r: r[at])
    for k in targets:
        out[str(k)] = {y.name: float(tree.leaf(lt, rows[k]))}
    return out


def main(path, picks=None):
    g = guess(path, picks)
    for k, v in g.items():
        for name, val in v.items():
            print("row %s: guessed %s = %.4g" % (k, name, val))
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
