import sys, json
from ezr import csv, Tbl, Tree, the


def fnum(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return 0.0


def walk(t, out):
    if t.at is not None:
        out.add((t.at, t.v))
        walk(t.yes, out)
        walk(t.no, out)


def explain(path, r):
    the.leaf, the.maxd = 1, 12
    tbl = Tbl(csv(path))
    cols = tbl.cols
    gi = [c.at for c in cols.y]
    rows = [x for x in tbl.rows if all(x[g] != "?" for g in gi)]
    Y = lambda x: sum(fnum(x[g]) for g in gi)
    tree = Tree(tbl, rows, Y)
    row = list(tbl.rows[r])
    actual = Y(row) if all(row[g] != "?" for g in gi) else None
    splits = set()
    walk(tree, splits)

    distinct = {}
    for c in cols.x:
        distinct[c.at] = sorted({x[c.at] for x in tbl.rows if x[c.at] != "?"},
                                key=lambda z: (isinstance(z, str), z))
    sd = {c.at: (c.div() if hasattr(c, "mu") else 1.0) or 1.0 for c in cols.x}

    def cands(c, cur):
        out = set()
        ds = distinct[c.at]
        if hasattr(c, "mu"):
            for at, v in splits:
                if at == c.at:
                    out.add(v)
                    up = [d for d in ds if d > v]
                    if up:
                        out.add(up[0])
        else:
            out.update(ds)
        out.discard(cur)
        return out

    def cost(c, a, b):
        if hasattr(c, "mu"):
            if a == "?":
                return 1.0
            return abs(fnum(a) - fnum(b)) / sd[c.at]
        return 1.0

    start = tree.leaf(tbl, row)
    changes = {}
    cur = list(row)
    pred = start
    for _ in range(5):
        if pred < 0.5 and changes or (pred < 0.5 and actual == 0):
            break
        best = None
        for c in cols.x:
            if c.at in changes:
                continue
            for v in cands(c, cur[c.at]):
                t = list(cur)
                t[c.at] = v
                p = tree.leaf(tbl, t)
                k = (p >= 0.5, cost(c, cur[c.at], v) if p < 0.5 else p,
                     cost(c, cur[c.at], v))
                if best is None or k < best[0]:
                    best = (k, c, v, p)
        if best is None:
            break
        _, c, v, p = best
        changes[c.name] = v
        cur[c.at] = v
        pred = p
        if pred < 0.5:
            break
    return row, actual, start, changes, pred, cols


def main():
    path = sys.argv[1]
    r = int(sys.argv[2])
    row, actual, start, changes, pred, cols = explain(path, r)
    print("Row %d: flagged score %s (model estimate %.2f)." % (r, actual, start))
    if not changes:
        print("No change found/needed.")
    else:
        print("Smallest change predicted to un-flag it (model estimate now %.2f):" % pred)
        for k, v in changes.items():
            old = row[[c.name for c in cols.all].index(k)]
            print("  %s: %s -> %s" % (k, old, v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
