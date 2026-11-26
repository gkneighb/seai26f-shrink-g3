import sys, json
from ezr import Tbl, Tree, Num, csv, TINY


def paths(t, conds, out):
    if t.at is None:
        out.append((t.mu, list(conds)))
        return
    paths(t.yes, conds + [(t.at, True, t.v)], out)
    paths(t.no, conds + [(t.at, False, t.v)], out)


def next_above(vals, v):
    bigger = [x for x in vals if x > v]
    return min(bigger) if bigger else v + 1


def plan(tbl, row, conds):
    new = {}
    cols = tbl.cols.all
    for at, yes, v in conds:
        c = cols[at]
        cur = new.get(at, row[at])
        if cur == "?":
            continue
        if isinstance(c, Num):
            if yes and not cur <= v:
                new[at] = v
            elif not yes and cur <= v:
                vals = {r[at] for r in tbl.rows if r[at] != "?"}
                new[at] = next_above(vals, v)
        else:
            if yes and cur != v:
                new[at] = v
            elif not yes and cur == v:
                alts = [r[at] for r in tbl.rows if r[at] not in ("?", v)]
                if not alts:
                    return None
                new[at] = alts[0]
    for at, yes, v in conds:
        c = cols[at]
        cur = new.get(at, row[at])
        if not (c.holds(cur, v) == yes or cur == "?"):
            return None
    return {a: x for a, x in new.items() if x != row[a]}


def main():
    f = sys.argv[1]
    n = int(sys.argv[2])
    tbl = Tbl(csv(f))
    names = tbl.cols.names
    lm, fe = names.index("Is_LM+"), names.index("Is_FE+")
    row = tbl.rows[n]
    print("Row %d: Is_LM+=%s Is_FE+=%s" % (n, row[lm], row[fe]))
    if row[lm] == 0 and row[fe] == 0:
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    Y = lambda r: r[lm] + r[fe]
    tree = Tree(tbl, tbl.rows, Y)
    out = []
    paths(tree, [], out)
    out.sort(key=lambda p: p[0])
    zero = [p for p in out if p[0] <= 1e-9]
    cands = zero if zero else out[:1]
    best = None
    for mu, conds in cands:
        ch = plan(tbl, row, conds)
        if ch is None:
            continue
        cost = 0
        for a, x in ch.items():
            c = tbl.cols.all[a]
            sd = c.div() if isinstance(c, Num) else 1
            cost += abs(x - row[a]) / (sd + TINY) if isinstance(c, Num) else 1
        key = (mu, len(ch), cost)
        if best is None or key < best[0]:
            best = (key, ch)
    if best is None:
        print("No feasible change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch = best[1]
    res = {}
    for a, x in ch.items():
        res[names[a]] = x
        print("Change %s: %s -> %s" % (names[a], row[a], x))
    print("Predicted leaf flag rate: %.3f" % best[0][0])
    print("RESULT " + json.dumps({"changes": res}))


if __name__ == "__main__":
    main()
