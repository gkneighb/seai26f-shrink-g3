import sys, json, itertools
from ezr import csv, Tbl, Tree, Num, Sym


def collect(node, out):
    if node.at is not None:
        out.add((node.at, node.v))
        collect(node.yes, out)
        collect(node.no, out)


def cost(c, old, new):
    if isinstance(c, Sym):
        return 1.0
    return abs(c.norm(new) - c.norm(old))


def main(path, k):
    t = Tbl(csv(path))
    names = t.cols.names
    ys = [c.at for c in t.cols.y]
    rows = [r for r in t.rows if all(r[a] != "?" for a in ys)]
    row = t.rows[k]
    S = {id(r): sum(r[a] for a in ys) for r in rows}
    Y = lambda r: S[id(r)]
    tree = Tree(t, rows, Y)
    cuts = set()
    collect(tree, cuts)
    pred = lambda r: tree.leaf(t, r)
    print("Row %d current goals: %s" % (k, {names[a]: row[a] for a in ys}))
    print("Tree-predicted smell score now: %.3f" % pred(row))
    cands = {}
    for at, v in cuts:
        c = t.cols.all[at]
        if c not in t.cols.x:
            continue
        old = row[at]
        vals = set([v])
        col = sorted(set(r[at] for r in rows if r[at] != "?"),
                     key=lambda z: (str(type(z)), z))
        if isinstance(c, Num):
            bigger = [x for x in col if x > v]
            if bigger:
                vals.add(bigger[0])
        else:
            vals.update(col)
        for x in vals:
            if x != old:
                cands.setdefault(at, {})[x] = cost(c, old, x) if old != "?" else 1.0
    best = None
    cols = sorted(cands)
    for n in (1, 2, 3):
        for combo in itertools.combinations(cols, n):
            for vals in itertools.product(*[list(cands[a].items()) for a in combo]):
                r2 = list(row)
                for a, (x, _) in zip(combo, vals):
                    r2[a] = x
                p = pred(r2)
                if p < 0.5:
                    cs = sum(cc for _, cc in vals)
                    if best is None or cs < best[0]:
                        best = (cs, combo, vals, p)
        if best:
            break
    changes = {}
    if best:
        for a, (x, _) in zip(best[1], best[2]):
            changes[names[a]] = x
        print("Smallest change found (predicted smell score %.3f):" % best[3])
    else:
        unflag = [r for r in rows if S[id(r)] == 0]
        if unflag:
            near = min(unflag, key=lambda r: t.distx(row, r))
            diffs = []
            for c in t.cols.x:
                if near[c.at] != row[c.at] and near[c.at] != "?":
                    diffs.append((-cost(c, row[c.at], near[c.at]) if row[c.at] != "?" else -1, c.at))
            diffs.sort()
            for _, a in diffs[:3]:
                changes[names[a]] = near[a]
        print("Fallback: move toward nearest unflagged method:")
    for n, v in changes.items():
        print("  %s: %s -> %s" % (n, row[names.index(n)], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
