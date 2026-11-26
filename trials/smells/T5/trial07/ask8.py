import sys, json
import ezr
from ezr import Tbl, Tree, Num, csv, TINY


def collect(t, path, out):
    if t.at is None:
        out.append((t.mu, path, len(t.here.rows)))
        return
    collect(t.yes, path + [(t.at, t.v, True)], out)
    collect(t.no, path + [(t.at, t.v, False)], out)


def plan(tbl, row, path):
    lo, hi = {}, {}
    for at, v, yes in path:
        if yes:
            hi[at] = min(hi.get(at, ezr.huge), v)
        else:
            lo[at] = max(lo.get(at, -ezr.huge), v)
    changes, cost = {}, 0.0
    for at in set(lo) | set(hi):
        x = row[at]
        L, H = lo.get(at, -ezr.huge), hi.get(at, ezr.huge)
        if x == "?" or (L < x <= H):
            continue
        if x <= L:
            vals = sorted({r[at] for r in tbl.rows
                           if r[at] != "?" and r[at] > L and r[at] <= H})
            if not vals:
                return None
            new = vals[0]
        else:
            vals = sorted({r[at] for r in tbl.rows
                           if r[at] != "?" and L < r[at] <= H})
            if not vals:
                return None
            new = vals[-1]
        c = tbl.cols.all[at]
        changes[c.name] = new
        cost += abs(new - x) / (c.div() + TINY)
    return changes, cost


def main(file, idx):
    ezr.the.maxd = 6
    tbl = Tbl(csv(file))
    row = tbl.rows[idx]
    ys = [c.at for c in tbl.cols.y]
    names = [tbl.cols.all[a].name for a in ys]
    print("Row %d goals: %s" % (idx, dict(zip(names, [row[a] for a in ys]))))
    if all(row[a] == 0 for a in ys):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    Y = lambda r: sum(r[a] for a in ys)
    labeled = [r for r in tbl.rows if all(r[a] != "?" for a in ys)]
    tree = Tree(tbl, labeled, Y, Num)
    leaves = []
    collect(tree, [], leaves)
    best = None
    for mu, path, n in leaves:
        p = plan(tbl, row, path)
        if p is None:
            continue
        ch, cost = p
        key = (round(mu, 3), len(ch), cost)
        if best is None or key < best[0]:
            best = (key, ch, mu, n)
    if best is None:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    _, ch, mu, n = best
    print("Target leaf: %d similar methods, mean flag count %.2f" % (n, mu))
    for k, v in ch.items():
        print("  change %s: %s -> %s" % (k, row[tbl.cols.names.index(k)], v))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
