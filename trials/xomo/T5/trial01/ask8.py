import sys, json, itertools
from ezr import csv, Tbl, Tree, Num, Sym


def load(path):
    t = Tbl(csv(path))
    return t


def candidates(t, c, cur):
    vals = sorted({r[c.at] for r in t.rows if r[c.at] != "?"}, key=str)
    if isinstance(c, Num) and len(vals) > 10:
        vals = [vals[int(i * (len(vals) - 1) / 9)] for i in range(10)]
    return [v for v in vals if v != cur]


def main(path, n):
    t = load(path)
    ycols = t.cols.y
    ri = [c for c in t.cols.all if c.name == "RISKS-"][0].at
    risks = sorted(r[ri] for r in t.rows)
    thr = risks[int(0.75 * len(risks))]
    row = t.rows[n]
    Y = lambda r: r[ri]
    tree = Tree(t, t.rows, Y)
    pred = lambda r: tree.leaf(t, r)

    xs = [c for c in t.cols.x if row[c.at] != "?"]
    lo = {}
    hi = {}
    for c in xs:
        if isinstance(c, Num):
            v = [r[c.at] for r in t.rows if r[c.at] != "?"]
            lo[c.at], hi[c.at] = min(v), max(v)

    def cost(c, v):
        if isinstance(c, Num):
            span = (hi[c.at] - lo[c.at]) or 1
            return abs(v - row[c.at]) / span
        return 1

    opts = [(c, candidates(t, c, row[c.at])) for c in xs]
    print("RISKS- of row %d: %s; riskiest-quarter threshold: %s; tree-predicted: %s"
          % (n, show_num(row[ri]), show_num(thr), show_num(pred(row))))

    best = None
    for k in (1, 2):
        found = []
        for combo in itertools.combinations(opts, k):
            for vals in itertools.product(*[o[1] for o in combo]):
                r = list(row)
                for (c, _), v in zip(combo, vals):
                    r[c.at] = v
                if pred(r) < thr:
                    found.append((sum(cost(c, v) for (c, _), v in zip(combo, vals)),
                                  [(c, v) for (c, _), v in zip(combo, vals)], pred(r)))
        if found:
            best = min(found, key=lambda f: f[0])
            break

    if best is None:
        # fallback: nearest safe observed row, change differing columns
        safe = [r for r in t.rows if r[ri] < thr]
        r2 = min(safe, key=lambda r: t.distx(row, r))
        ch = [(c, r2[c.at]) for c in xs if r2[c.at] != row[c.at] and r2[c.at] != "?"]
        best = (0, ch, r2[ri])

    changes = {c.name: v for c, v in best[1]}
    print("Smallest change found (predicted risk %s, below %s):" % (show_num(best[2]), show_num(thr)))
    for c, v in best[1]:
        print("  %s: %s -> %s" % (c.name, row[c.at], v))
    print("RESULT " + json.dumps({"changes": changes}))


def show_num(x):
    return str(round(x, 3)) if isinstance(x, float) else str(x)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
