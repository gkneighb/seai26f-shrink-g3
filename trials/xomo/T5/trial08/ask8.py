import sys, json, itertools
from ezr import Tbl, Tree, Num, csv, adds


def load(path):
    return Tbl(csv(path))


def candidates(tbl, c, rows):
    vals = sorted({r[c.at] for r in rows if r[c.at] != "?"})
    if len(vals) > 20:
        vals = [vals[int(i * (len(vals) - 1) / 19)] for i in range(20)]
    return vals


def cost(c, rng, old, new):
    if isinstance(c, Num):
        return abs(new - old) / (rng or 1)
    return 1.0


def analyse(path, idx):
    tbl = load(path)
    names = tbl.cols.names
    ri = names.index("RISKS-")
    rows = tbl.rows
    risks = sorted(r[ri] for r in rows)
    thr = risks[int(len(risks) * 0.75)]
    Y = lambda r: r[ri]
    tree = Tree(tbl, rows, Y)
    row = rows[idx]
    print("row %d RISKS- = %s ; riskiest-quarter threshold = %s" % (idx, row[ri], thr))
    if row[ri] < thr:
        print("Row is not in the riskiest quarter; no change needed.")
        return {}
    cur = tree.leaf(tbl, row)
    print("model-predicted risk now: %.3f" % cur)
    cols = [c for c in tbl.cols.x if row[c.at] != "?"]
    rng = {}
    cand = {}
    for c in cols:
        v = [r[c.at] for r in rows if r[c.at] != "?"]
        if isinstance(c, Num):
            rng[c.at] = (max(v) - min(v)) or 1
        else:
            rng[c.at] = 1
        cand[c.at] = [x for x in candidates(tbl, c, rows) if x != row[c.at]]

    def trial(changes):
        r = list(row)
        for at, v in changes:
            r[at] = v
        return tree.leaf(tbl, r)

    for k in (1, 2, 3):
        best = None
        for combo in itertools.combinations(cols, k):
            for vals in itertools.product(*[cand[c.at] for c in combo]):
                ch = [(c.at, v) for c, v in zip(combo, vals)]
                p = trial(ch)
                if p < thr:
                    cs = sum(cost(c, rng[c.at], row[c.at], v)
                             for c, v in zip(combo, vals))
                    key = (cs, p)
                    if best is None or key < best[0]:
                        best = (key, ch, p)
            if k == 3 and best:
                pass
        if best:
            out = {names[at]: v for at, v in best[1]}
            print("Smallest change found (%d column(s)): %s" % (k, out))
            print("predicted risk after change: %.3f" % best[2])
            return out
    print("No change found that leaves the riskiest quarter.")
    return {}


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    changes = analyse(path, idx)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
