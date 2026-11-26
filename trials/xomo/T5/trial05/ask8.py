import sys, itertools
from ezr import Tbl, Tree, csv, the


def load(path):
    t = Tbl(csv(path))
    return t


def main(path, idx):
    t = Tbl(csv(path))
    cols = t.cols
    ycol = [c for c in cols.y if c.name.startswith("RISKS")][0]
    ra = ycol.at
    rows = [r for r in t.rows if r[ra] != "?"]
    n = len(rows)
    srt = sorted((r[ra] for r in rows), reverse=True)
    thresh = srt[max(0, n // 4 - 1)]
    row = t.rows[idx]
    risk = row[ra]
    print("rows=%d  riskiest-quarter threshold RISKS- >= %s" % (n, thresh))
    print("row %d has RISKS- = %s" % (idx, risk))
    if risk < thresh:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + __import__("json").dumps({"changes": {}}))
        return
    tree = Tree(t, rows, Y=lambda r: r[ra])
    base = tree.leaf(t, row)
    print("model-predicted risk now: %.3f" % base)
    xs = [c for c in cols.x if c.name != "DATA" and row[c.at] != "?"]
    rng = {}
    cand = {}
    for c in xs:
        vals = sorted({r[c.at] for r in t.rows if r[c.at] != "?"},
                      key=lambda v: (str(type(v)), v))
        cand[c.name] = [v for v in vals if v != row[c.at]]
        nums = [v for v in vals if isinstance(v, (int, float))]
        rng[c.name] = (max(nums) - min(nums)) if len(nums) > 1 else 1

    def cost(c, v):
        o = row[c.at]
        if isinstance(o, (int, float)) and isinstance(v, (int, float)):
            return abs(v - o) / (rng[c.name] or 1)
        return 1.0

    def pred(chg):
        r = list(row)
        for c, v in chg:
            r[c.at] = v
        return tree.leaf(t, r)

    best = None
    for k in (1, 2):
        for combo in itertools.combinations(xs, k):
            for vs in itertools.product(*[cand[c.name] for c in combo]):
                chg = list(zip(combo, vs))
                p = pred(chg)
                if p < thresh:
                    cst = sum(cost(c, v) for c, v in chg)
                    if best is None or cst < best[0]:
                        best = (cst, p, chg)
        if best:
            break
    if not best:
        # fallback: best single change by predicted risk
        for c in xs:
            for v in cand[c.name]:
                p = pred([(c, v)])
                if best is None or p < best[1]:
                    best = (cost(c, v), p, [(c, v)])
    cst, p, chg = best
    changes = {c.name: v for c, v in chg}
    for c, v in chg:
        print("change %s: %s -> %s" % (c.name, row[c.at], v))
    print("predicted risk after change: %.3f (threshold %s)" % (p, thresh))
    print("RESULT " + __import__("json").dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
