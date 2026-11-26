import sys
from itertools import combinations
from ezr import Tbl, Tree, csv


def cands(rows, c, cur):
    vals = sorted({r[c.at] for r in rows if r[c.at] != "?"}, key=lambda v: (str(type(v)), v))
    if len(vals) > 16:
        vals = [vals[int(i * (len(vals) - 1) / 15)] for i in range(16)]
    return [v for v in vals if v != cur]


def cost(c, rng, old, new):
    if isinstance(old, (int, float)) and isinstance(new, (int, float)) and rng.get(c.at, 0) > 0:
        return abs(new - old) / rng[c.at]
    return 1.0


def main(file, idx):
    tbl = Tbl(csv(file))
    names = tbl.cols.names
    ri = names.index("RISKS-")
    risks = sorted(r[ri] for r in tbl.rows)
    n = len(risks)
    thr = risks[(3 * n) // 4]
    row = tbl.rows[idx]
    tree = Tree(tbl, tbl.rows, Y=lambda r: r[ri])
    xs = [c for c in tbl.cols.x if c.name != "DATA"]
    rng = {}
    for c in xs:
        v = [r[c.at] for r in tbl.rows if isinstance(r[c.at], (int, float)) and not isinstance(r[c.at], bool)]
        rng[c.at] = (max(v) - min(v)) if v else 0
    base = tree.leaf(tbl, row)
    print("riskiest-quarter threshold RISKS- >= %.3f; row %d has RISKS- %s (model %.3f)"
          % (thr, idx, row[ri], base))
    options = {c.at: cands(tbl.rows, c, row[c.at]) for c in xs}

    def pred(ch):
        r = list(row)
        for a, v in ch.items():
            r[a] = v
        return tree.leaf(tbl, r)

    best = None
    fallback = None
    for k in (1, 2):
        for cs in combinations(xs, k):
            def rec(i, ch):
                nonlocal best, fallback
                if i == len(cs):
                    p = pred(ch)
                    cst = sum(cost(c, rng, row[c.at], ch[c.at]) for c in cs)
                    if fallback is None or p < fallback[0]:
                        fallback = (p, cst, dict(ch))
                    if p < thr and p < base:
                        if best is None or cst < best[1]:
                            best = (p, cst, dict(ch))
                    return
                c = cs[i]
                for v in options[c.at]:
                    ch[c.at] = v
                    rec(i + 1, ch)
                ch.pop(c.at, None)
            rec(0, {})
        if best:
            break
    pick = best or fallback
    changes = {}
    if pick:
        for a, v in pick[2].items():
            changes[names[a]] = v
        print("recommended change (predicted RISKS- %.3f): %s" % (pick[0], changes))
    else:
        print("no change found")
    import json
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
