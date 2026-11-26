import sys, json, itertools
from ezr import Tbl, Tree, csv, the


def load(path):
    return Tbl(csv(path))


def span(rows, at):
    vs = [r[at] for r in rows if isinstance(r[at], (int, float))]
    return (max(vs) - min(vs)) or 1 if vs else 1


def dist(old, new, sp):
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return abs(old - new) / sp
    return 1.0


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2])
    tbl = load(path)
    rows = tbl.rows
    ycol = tbl.cols.y[0].at
    ys = sorted(r[ycol] for r in rows)
    med = ys[len(ys) // 2]
    if len(ys) % 2 == 0:
        med = (ys[len(ys) // 2 - 1] + ys[len(ys) // 2]) / 2
    row = rows[idx]
    print("row %d cost %.4g, median %.4g" % (idx, row[ycol], med))
    if row[ycol] <= med:
        print("already at or under the median; no change needed")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    the.maxd = 6
    tree = Tree(tbl, rows, Y=lambda r: r[ycol])
    xs = tbl.cols.x
    vals = {c.at: sorted({r[c.at] for r in rows}, key=lambda v: (str(type(v)), v)) for c in xs}
    spans = {c.at: span(rows, c.at) for c in xs}

    def pred(r):
        return tree.leaf(tbl, r)

    def trial(changes):
        r = list(row)
        for at, v in changes:
            r[at] = v
        return pred(r)

    best = None
    for k in (1, 2, 3):
        cands = []
        for combo in itertools.combinations(xs, k):
            lists = [[v for v in vals[c.at] if v != row[c.at]] for c in combo]
            for vs in itertools.product(*lists):
                ch = [(c.at, v) for c, v in zip(combo, vs)]
                p = trial(ch)
                if p < med:
                    size = sum(dist(row[a], v, spans[a]) for a, v in ch)
                    cands.append((size, p, ch))
        if cands:
            cands.sort(key=lambda t: (t[0], t[1]))
            best = cands[0]
            break
        if k == 2 and len(xs) > 8:
            pass
    changes = {}
    if best:
        for a, v in best[2]:
            changes[tbl.cols.names[a]] = v
        print("predicted cost after change: %.4g (median %.4g)" % (best[1], med))
        for a, v in best[2]:
            print("change %s: %s -> %s" % (tbl.cols.names[a], row[a], v))
    else:
        print("no change found that gets under the median")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
