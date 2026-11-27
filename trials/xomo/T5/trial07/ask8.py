import sys, json
from ezr import Tbl, Tree, Num, csv


def cand_values(tbl, c, cur):
    vals = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"},
                  key=lambda v: (str(type(v)), v))
    if len(vals) > 12 and isinstance(c, Num):
        vals = [vals[int(i * (len(vals) - 1) / 11)] for i in range(12)]
    return [v for v in vals if v != cur]


def cost(c, lo, hi, a, b):
    if isinstance(c, Num):
        return abs(a - b) / ((hi - lo) or 1)
    return 1.0


def main():
    tbl = Tbl(csv(sys.argv[1]))
    ri = int(sys.argv[2])
    row = tbl.rows[ri]
    names = tbl.cols.names
    risk = [c for c in tbl.cols.y if c.name == "RISKS-"][0].at
    risks = sorted(r[risk] for r in tbl.rows)
    cut = risks[int(0.75 * len(risks))]
    cur = row[risk]
    print("row %d RISKS- = %s ; riskiest quarter starts at %s" % (ri, cur, cut))
    tree = Tree(tbl, tbl.rows, Y=lambda r: r[risk])
    base = tree.leaf(tbl, row)
    print("model estimate for this plan: %.3f" % base)
    cols = [c for c in tbl.cols.x if c.name != "DATA"]
    rng = {}
    for c in cols:
        vs = [r[c.at] for r in tbl.rows if r[c.at] != "?"]
        rng[c.at] = (min(vs), max(vs)) if vs and isinstance(c, Num) else (0, 1)

    def pred(ch):
        r = list(row)
        for at, v in ch.items():
            r[at] = v
        return tree.leaf(tbl, r)

    def price(ch):
        return sum(cost(tbl.cols.all[at], rng[at][0], rng[at][1], row[at], v)
                   for at, v in ch.items())

    cands = {c.at: cand_values(tbl, c, row[c.at]) for c in cols}
    best = None
    for c in cols:
        for v in cands[c.at]:
            ch = {c.at: v}
            p = pred(ch)
            if p < cut:
                k = (price(ch), p)
                if best is None or k < best[0]:
                    best = (k, ch, p)
    if best is None:
        for i, c in enumerate(cols):
            for d in cols[i + 1:]:
                for v in cands[c.at]:
                    for w in cands[d.at]:
                        ch = {c.at: v, d.at: w}
                        p = pred(ch)
                        if p < cut:
                            k = (price(ch), p)
                            if best is None or k < best[0]:
                                best = (k, ch, p)
    if best is None:
        # fallback: lowest predicted single change
        for c in cols:
            for v in cands[c.at]:
                ch = {c.at: v}
                p = pred(ch)
                k = (p, price(ch))
                if best is None or k < best[0]:
                    best = (k, ch, p)
    changes = {}
    if best:
        for at, v in best[1].items():
            changes[names[at]] = v
            print("change %s: %s -> %s" % (names[at], row[at], v))
        print("estimated RISKS- after change: %.3f (cutoff %s)" % (best[2], cut))
    else:
        print("no change found")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
