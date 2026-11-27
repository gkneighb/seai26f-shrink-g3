import sys, json, itertools
from ezr import Tbl, Tree, csv, the


def load(path):
    return Tbl(csv(path))


def median(v):
    s = sorted(v)
    return s[len(s) // 2]


def search(tbl, row, gat, med):
    the.maxd = 6
    tree = Tree(tbl, tbl.rows, Y=lambda r: r[gat])
    xs = [c.at for c in tbl.cols.x]
    vals = {a: sorted({r[a] for r in tbl.rows if r[a] != "?"}) for a in xs}
    rng = {a: ((max(vals[a]) - min(vals[a])) or 1) for a in xs}

    def pred(r):
        return tree.leaf(tbl, r)

    def cost(a, v):
        return abs(v - row[a]) / rng[a]

    base = pred(row)
    best = None
    # single-knob changes
    for a in xs:
        for v in vals[a]:
            if v == row[a]:
                continue
            r = list(row); r[a] = v
            p = pred(r)
            if p < med:
                c = cost(a, v)
                if best is None or c < best[0]:
                    best = (c, {a: v}, p)
    if best is None:
        # pairs of knobs
        for a, b in itertools.combinations(xs, 2):
            for va in vals[a]:
                for vb in vals[b]:
                    if va == row[a] and vb == row[b]:
                        continue
                    r = list(row); r[a] = va; r[b] = vb
                    p = pred(r)
                    if p < med:
                        c = cost(a, va) + cost(b, vb)
                        if best is None or c < best[0]:
                            best = (c, {a: va, b: vb}, p)
    return base, best


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    tbl = load(path)
    gat = tbl.cols.y[0].at
    med = median([r[gat] for r in tbl.rows])
    row = tbl.rows[n]
    print("row %d: %s = %s, median = %s" % (n, tbl.cols.names[gat], row[gat], med))
    changes = {}
    if row[gat] < med:
        print("Already under the typical (median) cost; no change needed.")
    else:
        base, best = search(tbl, row, gat, med)
        if best is None:
            print("No small change found that is predicted to get under the median.")
        else:
            c, ch, p = best
            for a, v in ch.items():
                name = tbl.cols.names[a]
                print("change %s: %s -> %s" % (name, row[a], v))
                changes[name] = v
            print("model-predicted cost: %.4g (was predicted %.4g)" % (p, base))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
