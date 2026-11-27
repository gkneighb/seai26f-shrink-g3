import sys
import json
import math

from ask1 import load, num
from ask2 import feature_columns, GOALS


def gini_best(X, y, idx, feats, cands):
    best = None
    n = len(idx)
    tot = sum(y[i] for i in idx)
    base = tot / n
    for f in feats:
        for t in cands[f]:
            ln = lt = 0
            for i in idx:
                if X[i][f] <= t:
                    ln += 1
                    lt += y[i]
            rn = n - ln
            if ln < 5 or rn < 5:
                continue
            rt = tot - lt
            lp, rp = lt / ln, rt / rn
            imp = ln * lp * (1 - lp) + rn * rp * (1 - rp)
            if best is None or imp < best[0]:
                best = (imp, f, t)
    if best is None or best[0] >= n * base * (1 - base) - 1e-12:
        return None
    return best


def build_tree(X, y, idx, feats, cands, depth):
    p = sum(y[i] for i in idx) / len(idx)
    if depth == 0 or p in (0.0, 1.0) or len(idx) < 10:
        return p
    b = gini_best(X, y, idx, feats, cands)
    if b is None:
        return p
    _, f, t = b
    li = [i for i in idx if X[i][f] <= t]
    ri = [i for i in idx if X[i][f] > t]
    return (f, t, build_tree(X, y, li, feats, cands, depth - 1),
            build_tree(X, y, ri, feats, cands, depth - 1))


def predict(tree, x):
    while isinstance(tree, tuple):
        f, t, l, r = tree
        tree = l if x[f] <= t else r
    return tree


def analyse(header, rows, target):
    col = {h: i for i, h in enumerate(header)}
    feats = feature_columns(header)
    fidx = list(range(len(feats)))

    def vec(r):
        return [num(rows[r][i]) if i < len(rows[r]) else None for i in feats]

    raw = {}
    train = []
    for r in range(len(rows)):
        ys = [num(rows[r][col[g]]) if g in col and col[g] < len(rows[r]) else None
              for g in GOALS]
        if all(v is not None for v in ys):
            train.append(r)
    colvals = [[] for _ in feats]
    for r in train:
        v = vec(r)
        for j, a in enumerate(v):
            if a is not None:
                colvals[j].append(a)
    med = [sorted(c)[len(c) // 2] if c else 0.0 for c in colvals]
    sd = []
    for j, c in enumerate(colvals):
        if c:
            m = sum(c) / len(c)
            s = math.sqrt(sum((a - m) ** 2 for a in c) / len(c))
        else:
            s = 0.0
        sd.append(s or 1.0)

    def fill(r):
        return [med[j] if a is None else a for j, a in enumerate(vec(r))]

    X = {r: fill(r) for r in train}
    cands = {}
    values = {}
    for j in fidx:
        u = sorted(set(X[r][j] for r in train))
        values[j] = u
        if len(u) <= 25:
            cs = u[:-1]
        else:
            cs = sorted(set(u[int(q / 25 * (len(u) - 1))] for q in range(1, 25)))
        cands[j] = cs
    trees = []
    for g in GOALS:
        if g not in col:
            continue
        y = {r: num(rows[r][col[g]]) for r in train}
        trees.append(build_tree(X, y, train, fidx, cands, 6))
    cur = fill(target)
    curp = [predict(t, cur) for t in trees]
    thr = [min(0.5 - 1e-9, 0.5 * p) for p in curp]

    def ok(x):
        return all(predict(t, x) <= th for t, th in zip(trees, thr))

    def excess(x):
        return sum(max(0.0, predict(t, x) - th) for t, th in zip(trees, thr))

    if ok(cur) and all(p == 0 for p in curp):
        return {}, curp
    # candidate values per feature: values from data (plus 0), excluding current
    cv = {}
    for j in fidx:
        u = values[j]
        if len(u) > 40:
            u = sorted(set(u[int(q / 40 * (len(u) - 1))] for q in range(41)))
        s = set(u)
        s.add(0.0)
        s.discard(cur[j])
        cv[j] = sorted(s)

    def cost(j, v):
        return abs(v - cur[j]) / sd[j]

    best = None
    singles = []
    for j in fidx:
        bj = None
        for v in cv[j]:
            x = list(cur)
            x[j] = v
            e = excess(x)
            if e == 0:
                c = cost(j, v)
                if best is None or c < best[0]:
                    best = (c, {j: v})
            if bj is None or e < bj[0]:
                bj = (e, v)
        if bj:
            singles.append((bj[0], j))
    if best is None:
        singles.sort()
        top = [j for _, j in singles[:10]]
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                ja, jb = top[a], top[b]
                for va in cv[ja]:
                    for vb in cv[jb]:
                        x = list(cur)
                        x[ja], x[jb] = va, vb
                        if excess(x) == 0:
                            c = cost(ja, va) + cost(jb, vb)
                            if best is None or c < best[0]:
                                best = (c, {ja: va, jb: vb})
    if best is None:
        return None, curp
    ch = {}
    for j, v in best[1].items():
        v = float(v)
        ch[header[feats[j]]] = int(v) if v == int(v) else v
    return ch, curp


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    header, rows = load(sys.argv[1])
    target = int(sys.argv[2])
    col = {h: i for i, h in enumerate(header)}
    ch, curp = analyse(header, rows, target)
    st = {g: rows[target][col[g]] for g in GOALS if g in col}
    print(f"Row {target} current flags: {st}")
    if ch is None:
        print("No small change found that the model believes would un-flag this method; "
              "consider a larger refactor (split the method, move envious code).")
        ch = {}
    elif not ch:
        print("The model sees nothing to change; the method already looks unflagged.")
    else:
        print("Smallest change the model suggests to un-flag it (both Is_LM+ and Is_FE+ -> 0):")
        for k, v in ch.items():
            print(f"  {k}: {rows[target][col[k]]} -> {v}")
        print("This is an estimate from a model learned on the labelled methods.")
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
