import sys, json
from itertools import combinations
from ezr import csv, Tbl, Tree, the


def load(path):
    rows = list(csv(path))
    return Tbl(rows)


def main(path, idx):
    tbl = load(path)
    the.maxd = 6
    gi = [c.at for c in tbl.cols.y][0]
    rows = tbl.rows
    ys = sorted(r[gi] for r in rows)
    med = ys[len(ys) // 2]
    if len(ys) % 2 == 0:
        med = (ys[len(ys) // 2 - 1] + ys[len(ys) // 2]) / 2
    row = rows[idx]
    tree = Tree(tbl, rows, Y=lambda r: r[gi])
    cur_pred = tree.leaf(tbl, row)
    print("median bill: %.4g; row %d actual: %.4g; model estimate: %.4g"
          % (med, idx, row[gi], cur_pred))
    if row[gi] < med:
        print("Row is already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    xs = tbl.cols.x
    uniq, rng = {}, {}
    for c in xs:
        vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"))
        uniq[c.at] = vals
        rng[c.at] = (vals[-1] - vals[0]) or 1

    def pred(cells):
        t = list(row)
        for a, v in cells.items():
            t[a] = v
        return tree.leaf(tbl, t)

    def cost(a, v):
        return abs(v - row[a]) / rng[a]

    best = None
    for c in xs:
        for v in uniq[c.at]:
            if v == row[c.at]:
                continue
            if pred({c.at: v}) < med:
                k = cost(c.at, v)
                if best is None or k < best[0]:
                    best = (k, {c.at: v})
    if best is None:
        for a, b in combinations(xs, 2):
            for va in uniq[a.at]:
                if va == row[a.at]:
                    continue
                for vb in uniq[b.at]:
                    if vb == row[b.at]:
                        continue
                    if pred({a.at: va, b.at: vb}) < med:
                        k = cost(a.at, va) + cost(b.at, vb)
                        if best is None or k < best[0]:
                            best = (k, {a.at: va, b.at: vb})
    names = tbl.cols.names
    if best is None:
        print("No one- or two-knob change is predicted to get under the median.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch = {names[a]: v for a, v in best[1].items()}
    print("Smallest change predicted to get under the median (%.4g -> %.4g):"
          % (cur_pred, pred(best[1])))
    for a, v in best[1].items():
        print("  %s: %s -> %s" % (names[a], row[a], v))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
