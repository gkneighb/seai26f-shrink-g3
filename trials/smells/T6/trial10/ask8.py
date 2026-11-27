import sys, json
from itertools import combinations
from ezr import Tbl, csv, Tree, Num


def fnum(v):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    return None


def used_cols(t, tree, acc):
    if tree.at is not None:
        acc.add(tree.at)
        used_cols(t, tree.yes, acc)
        used_cols(t, tree.no, acc)
    return acc


def thresholds(tree, out):
    if tree.at is not None:
        out.setdefault(tree.at, set()).add(tree.v)
        thresholds(tree.yes, out)
        thresholds(tree.no, out)


def candidates(t, c, rows, th):
    vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"),
                  key=lambda v: (fnum(v) is None, fnum(v) if fnum(v) is not None else 0, str(v)))
    if len(vals) > 30:
        vals = [vals[int(i * (len(vals) - 1) / 29)] for i in range(30)]
    vals = list(vals)
    allv = sorted(set(r[c.at] for r in rows if r[c.at] != "?"),
                  key=lambda v: fnum(v) if fnum(v) is not None else 0)
    for v in th.get(c.at, ()):
        if v not in vals:
            vals.append(v)
        fv = fnum(v)
        if fv is not None:
            for a in allv:
                if fnum(a) is not None and fnum(a) > fv:
                    if a not in vals:
                        vals.append(a)
                    break
    return vals


def main():
    path = sys.argv[1]
    k = int(sys.argv[2])
    t = Tbl(csv(path))
    row = t.rows[k]
    ys = t.cols.y
    lab = [r for r in t.rows if all(r[c.at] != "?" for c in ys)]
    trees = []
    for c in ys:
        at = c.at
        Y = (lambda at: lambda r: fnum(r[at]) or 0.0)(at)
        trees.append(Tree(t, lab, Y, Num))
    cur = [tr.leaf(t, row) for tr in trees]
    thr = [min(0.5, m * 0.5) if m < 0.5 else 0.5 for m in cur]
    thr = [x if m < 0.5 else 0.5 for x, m in zip(thr, cur)]

    def ok(r):
        return all(tr.leaf(t, r) <= th for tr, th in zip(trees, thr))

    actual = [fnum(row[c.at]) for c in ys]
    if all(a == 0 for a in actual if a is not None) and None not in actual:
        print("Row %d is not flagged; no change needed." % k)
        print("RESULT " + json.dumps({"changes": {}}))
        return

    ths = {}
    for tr in trees:
        thresholds(tr, ths)
    rng = {}
    for c in t.cols.x:
        v = [fnum(r[c.at]) for r in t.rows if fnum(r[c.at]) is not None]
        rng[c.at] = (max(v) - min(v)) if v else 1.0
    cand = {c.at: [v for v in candidates(t, c, t.rows, ths) if v != row[c.at]]
            for c in t.cols.x}

    def cost(at, v):
        a, b = fnum(row[at]), fnum(v)
        if a is None or b is None:
            return 1.0
        return abs(a - b) / (rng[at] or 1.0)

    def attempt(cols):
        best = None
        def rec(i, r, cs, ch):
            nonlocal best
            if i == len(cols):
                if ok(r):
                    if best is None or cs < best[0]:
                        best = (cs, dict(ch))
                return
            at = cols[i]
            for v in cand[at]:
                old = r[at]
                r[at] = v
                ch[at] = v
                rec(i + 1, r, cs + cost(at, v), ch)
                r[at] = old
                del ch[at]
        rec(0, list(row), 0.0, {})
        return best

    cols_all = [c.at for c in t.cols.x]
    used = sorted(set().union(*[used_cols(t, tr, set()) for tr in trees]) &
                  set(cols_all))
    best = None
    for at in cols_all:
        b = attempt([at])
        if b and (best is None or b[0] < best[0]):
            best = b
    if best is None:
        for pair in combinations(used, 2):
            b = attempt(list(pair))
            if b and (best is None or b[0] < best[0]):
                best = b
    if best is None:
        for tri in combinations(used[:12], 3):
            b = attempt(list(tri))
            if b and (best is None or b[0] < best[0]):
                best = b
    names = t.cols.names
    if best is None:
        print("No small change found that un-flags row %d." % k)
        print("RESULT " + json.dumps({"changes": {}}))
        return
    changes = {names[at]: v for at, v in best[1].items()}
    print("Smallest change to un-flag row %d (both Is_LM+ and Is_FE+ -> 0):" % k)
    for at, v in best[1].items():
        print(" %s: %s -> %s" % (names[at], row[at], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
