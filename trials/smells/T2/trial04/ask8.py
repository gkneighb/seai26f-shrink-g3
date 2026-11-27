import sys
import json

from ask1 import load, num
from ask2 import feature_columns, GOALS

MAX_DEPTH = 8
MIN_LEAF = 3


def fmt(x):
    return int(x) if float(x).is_integer() else round(x, 4)


def gini(pos, n):
    if n == 0:
        return 0.0
    p = pos / n
    return 2 * p * (1 - p)


def build(X, y, idx, depth):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    if depth >= MAX_DEPTH or n < 2 * MIN_LEAF or pos == 0 or pos == n:
        return ("leaf", pos / n if n else 0.0)
    parent = gini(pos, n)
    best = None
    for j in range(len(X[0])):
        pairs = sorted((X[i][j], y[i]) for i in idx)
        vals = sorted(set(v for v, _ in pairs))
        if len(vals) < 2:
            continue
        if len(vals) > 24:
            cands = set(vals[int(k * (len(vals) - 1) / 24)] for k in range(24))
        else:
            cands = set(vals[:-1])
        cands.discard(vals[-1])
        cl = 0
        pl = 0
        ci = 0
        for t in sorted(cands):
            while ci < n and pairs[ci][0] <= t:
                cl += 1
                pl += pairs[ci][1]
                ci += 1
            cr = n - cl
            if cl < MIN_LEAF or cr < MIN_LEAF:
                continue
            g = parent - (cl * gini(pl, cl) + cr * gini(pos - pl, cr)) / n
            if best is None or g > best[0]:
                best = (g, j, t)
    if best is None or best[0] <= 1e-9:
        return ("leaf", pos / n)
    _, j, t = best
    left = [i for i in idx if X[i][j] <= t]
    right = [i for i in idx if X[i][j] > t]
    return ("node", j, t, build(X, y, left, depth + 1), build(X, y, right, depth + 1))


def predict(tree, x):
    while tree[0] == "node":
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree[1]


def used(tree, s):
    if tree[0] == "node":
        s.add(tree[1])
        used(tree[3], s)
        used(tree[4], s)


def thresholds(tree, d):
    if tree[0] == "node":
        d.setdefault(tree[1], set()).add(tree[2])
        thresholds(tree[3], d)
        thresholds(tree[4], d)


def solve(path, r):
    header, rows = load(path)
    col = {h: i for i, h in enumerate(header)}
    cols = feature_columns(header)
    X = [[(num(row[c]) if c < len(row) else None) or 0.0 for c in cols] for row in rows]
    gidx = [col[g] for g in GOALS if g in col]
    cur = [(num(rows[r][g]) or 0.0) if g < len(rows[r]) else 0.0 for g in gidx]
    if not any(cur):
        print(f"Row {r} is not flagged; no change needed.")
        return {}
    trees = []
    for g in gidx:
        lab, ids = [], []
        for i, row in enumerate(rows):
            v = num(row[g]) if g < len(row) else None
            lab.append(1 if v else 0)
            if v is not None:
                ids.append(i)
        trees.append(build(X, lab, ids, 0))

    x0 = X[r]

    def ok(x):
        return all(predict(t, x) < 0.5 for t in trees)

    ucols = set()
    th = {}
    for t in trees:
        used(t, ucols)
        thresholds(t, th)
    rng = {}
    for j in ucols:
        vs = [X[i][j] for i in range(len(X))]
        rng[j] = (max(vs) - min(vs)) or 1.0
    cand = {}
    for j in ucols:
        vs = sorted(set(X[i][j] for i in range(len(X))))
        c = set(vs[int(k * (len(vs) - 1) / 14)] for k in range(15)) if len(vs) > 15 else set(vs)
        c |= th.get(j, set())
        # also the value just above each threshold
        for t in th.get(j, set()):
            above = [v for v in vs if v > t]
            if above:
                c.add(above[0])
        c.discard(x0[j])
        cand[j] = sorted(c)

    def cost(j, v):
        return abs(v - x0[j]) / rng[j]

    best = None
    ul = sorted(ucols)
    for j in ul:
        for v in cand[j]:
            x = list(x0)
            x[j] = v
            if ok(x):
                c = cost(j, v)
                if best is None or c < best[0]:
                    best = (c, {j: v})
    if best is None:
        for a in range(len(ul)):
            for b in range(a + 1, len(ul)):
                ja, jb = ul[a], ul[b]
                for va in cand[ja]:
                    for vb in cand[jb]:
                        x = list(x0)
                        x[ja], x[jb] = va, vb
                        if ok(x):
                            c = cost(ja, va) + cost(jb, vb)
                            if best is None or c < best[0]:
                                best = (c, {ja: va, jb: vb})
    if best is None:
        # greedy: keep applying the change that reduces the max flag probability
        x = list(x0)
        ch = {}
        for _ in range(len(ul)):
            cur_s = sum(predict(t, x) for t in trees)
            bb = None
            for j in ul:
                for v in cand[j]:
                    y2 = list(x)
                    y2[j] = v
                    s = sum(predict(t, y2) for t in trees)
                    key = (s, cost(j, v))
                    if bb is None or key < bb[0]:
                        bb = (key, j, v)
            if bb is None or bb[0][0] >= cur_s:
                break
            x[bb[1]] = bb[2]
            ch[bb[1]] = bb[2]
            if ok(x):
                break
        best = (0, ch)
    changes = {}
    for j, v in best[1].items():
        changes[header[cols[j]]] = fmt(v)
    print(f"Row {r} is flagged (" + ", ".join(
        f"{header[g]}={fmt(c)}" for g, c in zip(gidx, cur)) + ").")
    if changes:
        print("Smallest change that un-flags it (per a model learned from the data):")
        for k, v in changes.items():
            print(f"  {k}: {fmt(x0[cols.index(col[k])])} -> {v}")
    else:
        print("No small change found that un-flags it.")
    return changes


def main():
    path = sys.argv[1]
    r = int(sys.argv[2])
    changes = solve(path, r)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
