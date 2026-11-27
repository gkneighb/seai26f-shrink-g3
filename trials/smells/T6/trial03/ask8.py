import sys, json
from itertools import combinations
from ezr import Tbl, Tree, Num, csv


def load(path):
    return Tbl(csv(path))


def used_cols(t, out):
    if t.at is not None:
        out.add(t.at)
        used_cols(t.yes, out)
        used_cols(t.no, out)
    return out


def main(argv):
    tbl = load(argv[1])
    i = int(argv[2])
    row = tbl.rows[i]
    ys = tbl.cols.y
    names = tbl.cols.names
    cur = [row[y.at] for y in ys]
    print("Row %d goals: %s" % (i, ", ".join("%s=%s" % (y.name, row[y.at]) for y in ys)))
    if all(isinstance(v, (int, float)) and v == 0 for v in cur):
        print("Already un-flagged: no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ok = [r for r in tbl.rows if r is not row and
          all(isinstance(r[y.at], (int, float)) for y in ys)]
    if len(ok) < 2:
        print("Not enough labelled data to suggest a change.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    trees = [Tree(tbl, ok, (lambda r, at=y.at: r[at]), Num) for y in ys]

    def pred(r):
        return max(t.leaf(tbl, r) for t in trees)

    cols = set()
    for t in trees:
        used_cols(t, cols)
    xcols = [c for c in tbl.cols.x if c.at in cols]
    cands = {}
    for c in xcols:
        vals = sorted({r[c.at] for r in ok if r[c.at] != "?"}, key=lambda v: (str(type(v)), v))
        cands[c.at] = vals

    def cost(c, v):
        return c.dist(row[c.at], v)

    base = list(row)
    best = None  # (cost, pred, changes)
    thr = 0.5
    for c in xcols:
        for v in cands[c.at]:
            if v == row[c.at]:
                continue
            r = list(base)
            r[c.at] = v
            p = pred(r)
            if p < thr:
                k = (cost(c, v), p)
                if best is None or k < best[0]:
                    best = (k, {c.at: v})
    if best is None and len(xcols) >= 2:
        for a, b in combinations(xcols, 2):
            for va in cands[a.at]:
                if va == row[a.at]:
                    continue
                for vb in cands[b.at]:
                    if vb == row[b.at]:
                        continue
                    r = list(base)
                    r[a.at], r[b.at] = va, vb
                    p = pred(r)
                    if p < thr:
                        k = (cost(a, va) + cost(b, vb), p)
                        if best is None or k < best[0]:
                            best = (k, {a.at: va, b.at: vb})
    if best is None:
        # greedy multi-step
        r = list(base)
        chosen = {}
        for _ in range(len(xcols)):
            cur_p = pred(r)
            if cur_p < thr:
                break
            move = None
            for c in xcols:
                if c.at in chosen:
                    continue
                for v in cands[c.at]:
                    if v == row[c.at]:
                        continue
                    r2 = list(r)
                    r2[c.at] = v
                    p = pred(r2)
                    k = (p, cost(c, v))
                    if move is None or k < move[0]:
                        move = (k, c.at, v)
            if move is None or move[0][0] >= cur_p:
                break
            chosen[move[1]] = move[2]
            r[move[1]] = move[2]
        best = ((0, pred(r)), chosen)
    changes = {names[a]: v for a, v in best[1].items()}
    if changes:
        print("Smallest change predicted to un-flag it (both Is_LM+ and Is_FE+ -> 0):")
        for k, v in changes.items():
            print("  %s: %s -> %s" % (k, row[names.index(k)], v))
    else:
        print("No input change found that un-flags this method.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv)
