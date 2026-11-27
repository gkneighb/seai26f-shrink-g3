import sys, json
from itertools import combinations
import ezr
from ezr import Tbl, Tree, csv, the


def load(path):
    t = Tbl(csv(path))
    return t


def analyse(t, ri, idx, tree, thr):
    row = t.rows[idx]
    risk = row[ri]
    print("row %d: RISKS- = %s, riskiest-quarter threshold = %s" % (idx, risk, thr))
    if risk < thr:
        print("row is not in the riskiest quarter; no change needed")
        return {}
    xs = t.cols.x
    cands = {}
    for c in xs:
        vals = sorted({r[c.at] for r in t.rows if r[c.at] != "?"},
                      key=lambda v: (str(type(v)), v))
        cands[c.at] = [v for v in vals if v != row[c.at]]
    rng = {}
    for c in xs:
        vs = [r[c.at] for r in t.rows if isinstance(r[c.at], (int, float))]
        rng[c.at] = (max(vs) - min(vs)) or 1 if vs else 1

    def cost(at, v):
        o = row[at]
        if isinstance(v, (int, float)) and isinstance(o, (int, float)):
            return abs(v - o) / rng[at]
        return 1

    def pred(ch):
        r = list(row)
        for at, v in ch.items():
            r[at] = v
        return tree.leaf(t, r)

    base = pred({})
    print("tree-predicted risk now: %.3f" % base)
    best = None
    singles = []
    for at, vs in cands.items():
        for v in vs:
            p = pred({at: v})
            singles.append((p, at, v))
            if p < thr:
                k = (1, cost(at, v), p)
                if best is None or k < best[0]:
                    best = (k, {at: v})
    if best is None:
        ats = list(cands)
        for a, b in combinations(ats, 2):
            for va in cands[a]:
                for vb in cands[b]:
                    p = pred({a: va, b: vb})
                    if p < thr:
                        k = (2, cost(a, va) + cost(b, vb), p)
                        if best is None or k < best[0]:
                            best = (k, {a: va, b: vb})
    if best is None:
        ch = {}
        for _ in range(len(xs)):
            opts = []
            for at, vs in cands.items():
                if at in ch: continue
                for v in vs:
                    c2 = dict(ch); c2[at] = v
                    opts.append((pred(c2), cost(at, v), at, v))
            if not opts: break
            o = min(opts)
            ch[o[2]] = o[3]
            if o[0] < thr: break
        best = ((len(ch), 0, pred(ch)), ch)
    ch = best[1]
    names = t.cols.names
    out = {names[at]: v for at, v in ch.items()}
    print("smallest recommended change (predicted risk %.3f):" % best[0][2])
    for k, v in out.items():
        print("  %s: %s -> %s" % (k, row[names.index(k)], v))
    return out


def main(argv):
    t = load(argv[1])
    names = t.cols.names
    ri = names.index("RISKS-")
    risks = sorted(r[ri] for r in t.rows)
    thr = risks[int(0.75 * len(risks))] if risks else 0
    the.maxd = 6
    tree = Tree(t, t.rows, Y=lambda r: r[ri])
    idxs = [int(a) for a in argv[2:]] or [0]
    result = {}
    for i in idxs:
        result = analyse(t, ri, i, tree, thr)
    print("RESULT " + json.dumps({"changes": result}))


if __name__ == "__main__":
    main(sys.argv)
