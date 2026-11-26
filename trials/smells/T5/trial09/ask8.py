import sys
import ezr
from ezr import Tbl, Tree, Num, csv, srand
from itertools import combinations


def used_cols(t, out):
    if t.at is not None:
        out.add(t.at)
        used_cols(t.yes, out)
        used_cols(t.no, out)
    return out


def main(file, idx):
    srand(1)
    tbl = Tbl(csv(file))
    cols = tbl.cols
    names = cols.names
    goals = [c.at for c in cols.y]
    inputs = [c.at for c in cols.x]
    rows = tbl.rows
    row = list(rows[idx])
    trees = []
    for g in goals:
        trees.append(Tree(tbl, rows, Y=(lambda r, g=g: r[g]), acc=Num))

    def score(r):
        return [t.leaf(tbl, r) for t in trees]

    def ok(s):
        return all(v < 0.5 for v in s)

    cur = score(row)
    print("row", idx, "flags", [row[g] for g in goals], "predicted", [round(v, 2) for v in cur])
    if all(row[g] == 0 for g in goals):
        print("Already un-flagged; no change needed.")
        print("RESULT " + __import__("json").dumps({"changes": {}}))
        return

    used = set()
    for t in trees:
        used_cols(t, used)
    used = [a for a in used if a in inputs]
    sd = {}
    cand = {}
    for a in used:
        c = cols.all[a]
        sd[a] = (c.div() + 1e-9) if isinstance(c, Num) else 1
        vals = sorted({r[a] for r in rows if r[a] != "?"}, key=lambda x: (str(type(x)), x))
        if len(vals) > 40:
            vals = [vals[int(i * (len(vals) - 1) / 39)] for i in range(40)]
        cand[a] = vals

    def cost(a, v):
        c = cols.all[a]
        if isinstance(c, Num):
            return abs(float(v) - float(row[a])) / sd[a]
        return 1.0

    def apply(ch):
        r = list(row)
        for a, v in ch:
            r[a] = v
        return r

    best = None
    for k in (1, 2):
        for combo in combinations(used, k):
            def rec(i, ch, cst):
                nonlocal best
                if i == len(combo):
                    s = score(apply(ch))
                    if ok(s) and (best is None or cst < best[0]):
                        best = (cst, list(ch))
                    return
                a = combo[i]
                for v in cand[a]:
                    if v == row[a]:
                        continue
                    rec(i + 1, ch + [(a, v)], cst + cost(a, v))
            rec(0, [], 0.0)
        if best:
            break

    if best is None:
        # greedy fallback
        ch = []
        r = list(row)
        for _ in range(len(used)):
            bs = None
            for a in used:
                for v in cand[a]:
                    r2 = list(r)
                    r2[a] = v
                    s = sum(score(r2)) + 0.01 * cost(a, v)
                    if bs is None or s < bs[0]:
                        bs = (s, a, v)
            if bs is None:
                break
            r[bs[1]] = bs[2]
            ch = [(a, v) for a, v in ch if a != bs[1]] + [(bs[1], bs[2])]
            if ok(score(r)):
                break
        best = (sum(cost(a, v) for a, v in ch), ch)

    changes = {names[a]: v for a, v in best[1]}
    final = score(apply(best[1]))
    print("Smallest recommended change:")
    for a, v in best[1]:
        print("  %s: %s -> %s" % (names[a], row[a], v))
    print("predicted smell scores after change (LM, FE):", [round(v, 2) for v in final])
    print("RESULT " + __import__("json").dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
