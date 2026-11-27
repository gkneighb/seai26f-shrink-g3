import sys, json
from ezr import Tbl, Tree, keysort, the


def load(path):
    from ezr import csv
    rows = list(csv(path))
    return rows[0], rows[1:]


def run(path, picks=None):
    header, data = load(path)
    order = picks if picks else list(range(len(data)))
    ycol = len(header) - 1
    seen = []          # labelled prior rows
    flagged = []
    tree = tbl = None
    thresh = None
    since = 0
    warm, every, q = 12, 4, 0.30
    for idx in order:
        row = data[idx]
        # decide before seeing goal
        if len(seen) >= warm:
            if tree is None or since >= every:
                tbl = Tbl([header] + [list(r) for r in seen])
                ys = sorted(tbl.disty(r) for r in tbl.rows)
                thresh = ys[int(q * (len(ys) - 1))]
                try:
                    tree = Tree(tbl, tbl.rows)
                except Exception:
                    tree = None
                since = 0
            if tree is not None:
                try:
                    guess = tree.leaf(tbl, row)
                    if guess <= thresh:
                        flagged.append(idx)
                except Exception:
                    pass
        # now the label arrives
        if row[ycol] != "?":
            seen.append(row)
            since += 1
    print("rows seen: %d, flagged as likely cheap: %d" % (len(order), len(flagged)))
    print("flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    path = sys.argv[1]
    picks = [int(a) for a in sys.argv[2:]] or None
    run(path, picks)


if __name__ == "__main__":
    main()
