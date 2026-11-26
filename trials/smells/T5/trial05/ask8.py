import sys, json
from ezr import Tbl, Tree, Num, Sym, csv, TINY


def leaves(t, path, out):
    if t.at is None:
        out.append((t, path))
    else:
        leaves(t.yes, path + [(t.at, t.v, True)], out)
        leaves(t.no, path + [(t.at, t.v, False)], out)


def plan(tbl, row, path, vals):
    ub, lb, eq, ne = {}, {}, {}, {}
    for at, v, yes in path:
        c = tbl.cols.all[at]
        if isinstance(c, Sym):
            if yes: eq[at] = v
            else: ne.setdefault(at, set()).add(v)
        elif yes:
            ub[at] = min(ub.get(at, v), v)
        else:
            lb[at] = max(lb.get(at, v), v)
    ch, cost = {}, 0.0
    for at, v in eq.items():
        if row[at] != v:
            ch[at] = v; cost += 1
    for at, s in ne.items():
        if at in eq:
            if eq[at] in s: return None
            continue
        if row[at] in s:
            alts = [x for x in vals[at] if x not in s]
            if not alts: return None
            ch[at] = alts[0]; cost += 1
    for at in set(ub) | set(lb):
        c = tbl.cols.all[at]
        if isinstance(c, Sym): continue
        u, l, x = ub.get(at, float("inf")), lb.get(at, -float("inf")), row[at]
        if l >= u: return None
        if x == "?": continue
        if x > u: new = u
        elif x <= l:
            ups = [y for y in vals[at] if y > l]
            if not ups: return None
            new = min(ups)
            if new > u: return None
        else: continue
        ch[at] = new
        cost += abs(new - x) / (c.div() + TINY)
    return ch, cost


def main():
    f, k = sys.argv[1], int(sys.argv[2])
    tbl = Tbl(csv(f))
    names = tbl.cols.names
    lm, fe = names.index("Is_LM+"), names.index("Is_FE+")
    row = tbl.rows[k]
    flag = lambda r: 1 if (r[lm] == 1 or r[fe] == 1) else 0
    print("row", k, "Is_LM+", row[lm], "Is_FE+", row[fe])
    if not flag(row):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    tree = Tree(tbl, tbl.rows, Y=flag)
    vals = {}
    for c in tbl.cols.x:
        vals[c.at] = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"},
                            key=lambda z: (str(type(z)), z))
    lv = []
    leaves(tree, [], lv)
    cands = []
    for leaf, path in lv:
        p = plan(tbl, row, path, vals)
        if p is None: continue
        cands.append((leaf.mu, p[1], len(p[0]), p[0]))
    good = [c for c in cands if c[0] < 0.2] or sorted(cands, key=lambda c: c[0])[:3]
    if not good:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    best = min(good, key=lambda c: (c[2], c[1]))
    changes = {names[at]: v for at, v in best[3].items()}
    print("Smallest change found (leaf flagged rate %.2f):" % best[0])
    for at, v in best[3].items():
        print("  %s: %s -> %s" % (names[at], row[at], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
