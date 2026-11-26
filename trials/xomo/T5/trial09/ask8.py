import sys, json, itertools
from ezr import Tbl, Tree, csv, the, srand


def load(path):
    return Tbl(csv(path))


def main(path, idx):
    tbl = load(path)
    names = tbl.cols.names
    rat = [i for i, n in enumerate(names) if n.endswith("RISKS-")][0]
    rows = tbl.rows
    risks = sorted(r[rat] for r in rows)
    thr = risks[(3 * len(risks)) // 4]
    row = rows[idx]
    the.maxd = 6
    tree = Tree(tbl, rows, lambda r: r[rat])
    cur = tree.leaf(tbl, row)
    print("riskiest-quarter threshold RISKS- >= %s" % thr)
    print("row %d: RISKS- = %s, tree estimate %.2f" % (idx, row[rat], cur))

    cols, vals, rng = [], {}, {}
    for c in tbl.cols.x:
        vs = sorted({r[c.at] for r in rows if r[c.at] != "?"})
        if len(vs) < 2:
            continue
        cols.append(c)
        vals[c.at] = vs
        rng[c.at] = (max(vs) - min(vs)) if not isinstance(vs[0], str) else 1

    def cost(c, v):
        o = row[c.at]
        if isinstance(v, str) or isinstance(o, str):
            return 1
        return abs(v - o) / (rng[c.at] or 1)

    def trial(chg):
        t = list(row)
        for c, v in chg:
            t[c.at] = v
        return tree.leaf(tbl, t)

    best = None
    for k in (1, 2, 3):
        cands = []
        if k < 3:
            for combo in itertools.combinations(cols, k):
                lists = [[(c, v) for v in vals[c.at] if v != row[c.at]]
                         for c in combo]
                for chg in itertools.product(*lists):
                    mu = trial(chg)
                    if mu < thr:
                        cands.append((sum(cost(c, v) for c, v in chg), mu, chg))
        else:
            # fallback: greedy additions
            chg = []
            for _ in range(3):
                opts = []
                for c in cols:
                    if any(c is d for d, _ in chg):
                        continue
                    for v in vals[c.at]:
                        if v != row[c.at]:
                            n = chg + [(c, v)]
                            opts.append((trial(n), n))
                if not opts:
                    break
                mu, chg = min(opts, key=lambda a: a[0])
                if mu < thr:
                    cands.append((sum(cost(c, v) for c, v in chg), mu, chg))
                    break
        if cands:
            best = min(cands, key=lambda a: (a[0], a[1]))
            break

    changes = {}
    if best:
        for c, v in best[2]:
            changes[names[c.at]] = v
            print("change %s: %s -> %s" % (names[c.at], row[c.at], v))
        print("estimated RISKS- after change: %.2f (threshold %s)" % (best[1], thr))
    else:
        print("no change found that leaves the riskiest quarter")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    srand(the.seed)
    main(sys.argv[1], int(sys.argv[2]))
