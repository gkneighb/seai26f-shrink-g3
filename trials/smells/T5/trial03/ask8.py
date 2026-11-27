import sys
from ezr import Tbl, Tree, csv, Num, adds


def predict(trees, tbl, row):
    return [t.leaf(tbl, row) for t in trees]


def cand_values(tbl, c, cap=40):
    vs = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"})
    if len(vs) > cap:
        vs = [vs[int(i * (len(vs) - 1) / (cap - 1))] for i in range(cap)]
    return vs


def cost(c, old, new):
    if isinstance(c, Num):
        return abs(new - old) / (c.div() + 1e-9)
    return 1.0


def main(argv):
    tbl = Tbl(csv(argv[1]))
    idx = int(argv[2])
    row = list(tbl.rows[idx])
    ys = tbl.cols.y
    trees = []
    for y in ys:
        at = y.at
        trees.append(Tree(tbl, tbl.rows, Y=(lambda r, at=at: r[at]), acc=Num))
    actual = [row[y.at] for y in ys]
    print("row", idx, "goals", {y.name: row[y.at] for y in ys})
    if all(a == 0 for a in actual):
        print("Already un-flagged.")
        print("RESULT " + __import__("json").dumps({"changes": {}}))
        return
    cands = {c.at: cand_values(tbl, c) for c in tbl.cols.x}
    cur = list(row)
    changes = {}
    score = lambda r: sum(predict(trees, tbl, r))
    ok = lambda r: all(p < 0.5 for p in predict(trees, tbl, r))
    for _ in range(5):
        if ok(cur):
            break
        best_ok, best_any = None, None
        base = score(cur)
        for c in tbl.cols.x:
            if c.at in changes:
                continue
            for v in cands[c.at]:
                if v == cur[c.at]:
                    continue
                r = list(cur)
                r[c.at] = v
                s = score(r)
                k = cost(c, row[c.at], v)
                if ok(r):
                    if best_ok is None or k < best_ok[0]:
                        best_ok = (k, c, v)
                elif s < base:
                    key = (s, k)
                    if best_any is None or key < best_any[0]:
                        best_any = (key, c, v)
        pick = best_ok or best_any
        if not pick:
            break
        c, v = pick[1], pick[2]
        cur[c.at] = v
        changes[c.at] = v
    out = {}
    for c in tbl.cols.x:
        if c.at in changes:
            out[c.name] = changes[c.at]
            print("change %s: %s -> %s" % (c.name, row[c.at], changes[c.at]))
    print("predicted goals after change:", [round(p, 2) for p in predict(trees, tbl, cur)])
    print("RESULT " + __import__("json").dumps({"changes": out}))


if __name__ == "__main__":
    main(sys.argv)
