import sys
from ezr import Tbl, Tree, csv, Num, Sym, show


def collect(t, path, out):
    if t.at is None:
        out.append((t.mu, len(t.here.rows), path))
        return
    collect(t.yes, path + [(t.at, True, t.v)], out)
    collect(t.no, path + [(t.at, False, t.v)], out)


def plan(tbl, row, path):
    """Return (changes dict, cost) for moving row into the leaf described by path."""
    names = tbl.cols.names
    need = {}
    for at, yes, v in path:
        need.setdefault(at, []).append((yes, v))
    changes, cost = {}, 0.0
    for at, conds in need.items():
        c = tbl.cols.all[at]
        x = row[at]
        vals = sorted({r[at] for r in tbl.rows if r[at] != "?"}, key=lambda z: (str(type(z)), z))
        if isinstance(c, Sym):
            yesv = [v for y, v in conds if y]
            nov = [v for y, v in conds if not y]
            if yesv:
                new = yesv[0]
            elif x in nov:
                alt = [z for z in vals if z not in nov]
                if not alt:
                    return None
                new = alt[0]
            else:
                continue
            if new != x:
                changes[names[at]] = new
                cost += 1
            continue
        hi, lo = float("inf"), -float("inf")
        for y, v in conds:
            if y: hi = min(hi, v)
            else: lo = max(lo, v)
        if x == "?":
            continue
        if lo >= hi:
            return None
        new = x
        if x > hi:
            new = hi
        elif x <= lo:
            ups = [z for z in vals if z > lo]
            new = ups[0] if ups else lo + 1
            if new > hi:
                return None
        if new != x:
            if isinstance(x, bool):
                new = bool(new)
            changes[names[at]] = new
            sd = c.div() or 1
            cost += 1 + abs(new - x) / sd * 0.01 + 0.0
    return changes, cost


def main(file, idx):
    tbl = Tbl(csv(file))
    names = tbl.cols.names
    lm, fe = names.index("Is_LM+"), names.index("Is_FE+")
    row = tbl.rows[idx]
    print("Row %d: Is_LM+=%s Is_FE+=%s" % (idx, row[lm], row[fe]))
    if not row[lm] and not row[fe]:
        print("Method is not flagged; no change needed.")
        print("RESULT " + __import__("json").dumps({"changes": {}}))
        return
    Y = lambda r: 1 if (r[lm] == 1 or r[fe] == 1) else 0
    tree = Tree(tbl, tbl.rows, Y)
    leaves = []
    collect(tree, [], leaves)
    best = None
    for mu, n, path in leaves:
        p = plan(tbl, row, path)
        if p is None:
            continue
        ch, cost = p
        key = (round(mu, 3) > 0.1, mu if mu > 0.1 else 0, cost)
        if best is None or key < best[0]:
            best = (key, ch, mu, n)
    changes = best[1] if best else {}
    if best:
        print("Target region: %d similar methods, %.0f%% flagged." % (best[3], 100 * best[2]))
    for k, v in changes.items():
        print("Change %s: %s -> %s" % (k, show(row[names.index(k)]), show(v)))
    if not changes:
        print("No feasible change found.")
    import json
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
