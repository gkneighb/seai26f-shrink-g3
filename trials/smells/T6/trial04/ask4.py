import sys, json
from ezr import Tbl, Tree, csv


def dist(t, row):
    # distance to heaven from raw goals; uses only this row, no table-wide stats
    ys = [row[c.at] for c in t.cols.y]
    ys = [v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0 for v in ys]
    return (sum((1 - v) ** 2 for v in ys) / max(1, len(ys))) ** 0.5


def quantile(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))]


def main(file):
    t = Tbl(csv(file))
    warm, every = 20, 25
    hist, hy = [], []
    tree = None
    last = 0
    flagged = []
    for i, row in enumerate(t.rows):
        if len(hist) >= warm:
            if tree is None or len(hist) - last >= every:
                tree = Tree(t, list(hist), lambda r: dist(t, r))
                last = len(hist)
            pred = tree.leaf(t, row)
            q = quantile(hy, 0.25)
            mean = sum(hy) / len(hy)
            if pred <= q and pred < mean:
                flagged.append(i)
        d = dist(t, row)
        hist.append(row)
        hy.append(d)
    print("Flagged %d of %d arriving methods as likely worst offenders:" % (len(flagged), len(t.rows)))
    for i in flagged:
        print("row %d" % i)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1])
