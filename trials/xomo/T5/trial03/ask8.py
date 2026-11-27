import sys, json
from ezr import Tbl, Tree, csv, Sym, the


def leaves(t, path, out):
    if t.at is None:
        out.append((t, path))
        return
    leaves(t.yes, path + [(t.at, t.v, True)], out)
    leaves(t.no, path + [(t.at, t.v, False)], out)


def plan(tbl, row, path, vals, rng):
    """Cheapest edits to make row satisfy every constraint in path."""
    cols = tbl.cols.all
    bycol = {}
    for at, v, yes in path:
        bycol.setdefault(at, []).append((v, yes))
    changes, cost = {}, 0.0
    for at, cons in bycol.items():
        c = cols[at]
        ok = lambda x: all(c.holds(x, v) == yes for v, yes in cons)
        cur = row[at]
        if cur != "?" and ok(cur):
            continue
        cands = [x for x in vals[at] if ok(x)]
        if not cands:
            return None
        if isinstance(c, Sym) or cur == "?":
            new = cands[0]
            d = 1.0
        else:
            new = min(cands, key=lambda x: abs(x - cur))
            d = abs(new - cur) / (rng[at] or 1)
        changes[c.name] = new
        cost += 1 + d
    return cost, changes


def main():
    rows = list(csv(sys.argv[1]))
    tbl = Tbl(rows)
    names = tbl.cols.names
    ri = names.index("RISKS-")
    target = tbl.rows[int(sys.argv[2])]
    risks = sorted(r[ri] for r in tbl.rows)
    cutoff = risks[(3 * len(risks)) // 4]
    print("riskiest quarter: RISKS- >= %s; row risk = %s" % (cutoff, target[ri]))

    tree = Tree(tbl, tbl.rows, Y=lambda r: r[ri])
    lv = []
    leaves(tree, [], lv)
    vals, rng = {}, {}
    for c in tbl.cols.x:
        xs = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"}, key=lambda z: (str(type(z)), z))
        vals[c.at] = xs
        if xs and not isinstance(c, Sym):
            rng[c.at] = (xs[-1] - xs[0]) or 1
    good = [(t, p) for t, p in lv if t.mu < cutoff]
    if not good:
        good = [min(lv, key=lambda x: x[0].mu)]
    best = None
    for t, p in good:
        r = plan(tbl, target, p, vals, rng)
        if r and (best is None or r[0] < best[0]):
            best = (r[0], r[1], t.mu)
    changes = best[1] if best else {}
    if best:
        print("target leaf mean risk: %s" % show_num(best[2]))
        for k, v in changes.items():
            print("change %s: %s -> %s" % (k, target[names.index(k)], v))
    else:
        print("no change found")
    print("RESULT " + json.dumps({"changes": changes}))


def show_num(x):
    return "%.3g" % x


if __name__ == "__main__":
    main()
