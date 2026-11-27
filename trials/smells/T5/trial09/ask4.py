import sys, json
from ezr import Tbl, Tree, csv


def run(path):
    src = list(csv(path))
    header, data = src[0], src[1:]
    tbl = Tbl([header])
    tree = None
    thresh = None
    flagged = []
    warm, every = 20, 10
    for i, row in enumerate(data):
        if tree is not None:
            pred = tree.leaf(tbl, row)
            if pred <= thresh[0] and pred < thresh[1]:
                flagged.append(i)
        tbl.add(list(row))
        n = len(tbl.rows)
        if n >= warm and (n - warm) % every == 0:
            ys = sorted(tbl.disty(r) for r in tbl.rows)
            q = ys[max(0, len(ys) // 4 - 1)]
            mean = sum(ys) / len(ys)
            thresh = (q, mean)
            tree = Tree(tbl, list(tbl.rows))
    print("rows seen:", len(data), "flagged:", len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
