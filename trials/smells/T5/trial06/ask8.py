import sys
from ezr import *
import ezr


def load(path):
    return Tbl(csv(path))


def used_cols(t, out):
    if t.at is not None:
        out.add(t.at)
        used_cols(t.yes, out)
        used_cols(t.no, out)
    return out


def candidates(tbl, at, cap=30):
    vals = sorted({r[at] for r in tbl.rows if r[at] != "?"},
                  key=lambda v: float(v))
    if len(vals) > cap:
        step = (len(vals) - 1) / (cap - 1)
        vals = [vals[round(i * step)] for i in range(cap)]
    return vals


def main(path, rn):
    ezr.the.maxd = 6
    tbl = load(path)
    ys = tbl.cols.y
    row = tbl.rows[rn]
    ycols = [y.at for y in ys]
    sm = lambda r: sum(float(r[a]) for a in ycols)
    names = tbl.cols.names
    if sm(row) == 0:
        print("Row %d is not flagged; no change needed." % rn)
        print("RESULT " + json.dumps({"changes": {}}))
        return
    flags = [names[a] for a in ycols if float(row[a]) > 0]
    print("Row %d flagged with: %s" % (rn, ", ".join(flags)))
    train = [r for r in tbl.rows]
    tree = Tree(tbl, train, Y=sm)
    xcols = [c for c in tbl.cols.x if isinstance(c, Num)]
    xat = {c.at: c for c in xcols}
    used = [a for a in sorted(used_cols(tree, set())) if a in xat]

    def pred(r):
        return tree.leaf(tbl, r)

    def cost(at, v):
        sd = xat[at].div() + 1e-9
        return abs(float(v) - float(row[at])) / sd

    cands = {a: [v for v in candidates(tbl, a) if v != row[a]] for a in used}
    best = None
    # single column
    for a in used:
        for v in cands[a]:
            r = list(row); r[a] = v
            if pred(r) < 1e-9:
                c = cost(a, v)
                if best is None or c < best[0]:
                    best = (c, {a: v})
    # pairs
    if best is None:
        for i, a in enumerate(used):
            for b in used[i + 1:]:
                for va in cands[a]:
                    for vb in cands[b]:
                        r = list(row); r[a] = va; r[b] = vb
                        if pred(r) < 1e-9:
                            c = cost(a, va) + cost(b, vb)
                            if best is None or c < best[0]:
                                best = (c, {a: va, b: vb})
    changes = {}
    if best:
        changes = {names[a]: v for a, v in best[1].items()}
    else:
        clean = [r for r in tbl.rows if sm(r) == 0]
        if clean:
            near = min(clean, key=lambda r: tbl.distx(row, r))
            for c in xcols:
                if near[c.at] != row[c.at]:
                    changes[c.name] = near[c.at]
    for k, v in changes.items():
        print("Change %s: %s -> %s" % (k, row[names.index(k)], v))
    if not changes:
        print("No un-flagging change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
