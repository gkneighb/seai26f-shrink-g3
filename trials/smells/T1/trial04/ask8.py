import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def gini(pos, n):
    if n == 0:
        return 0.0
    p = pos / n
    return 2 * p * (1 - p)


def build(X, y, idx, feats, depth, min_leaf=5):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    if depth == 0 or pos == 0 or pos == n or n < 2 * min_leaf:
        return ("leaf", pos / n if n else 0.0)
    best = None
    base = gini(pos, n)
    for f in feats:
        vals = sorted(set(X[i][f] for i in idx))
        if len(vals) < 2:
            continue
        step = max(1, len(vals) // 30)
        cands = vals[:-1:step]
        order = sorted(idx, key=lambda i: X[i][f])
        for t in cands:
            l = [i for i in idx if X[i][f] <= t]
            nl = len(l)
            nr = n - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            pl = sum(y[i] for i in l)
            pr = pos - pl
            sc = (nl * gini(pl, nl) + nr * gini(pr, nr)) / n
            if best is None or sc < best[0]:
                best = (sc, f, t)
    if best is None or best[0] >= base - 1e-9:
        return ("leaf", pos / n)
    _, f, t = best
    l = [i for i in idx if X[i][f] <= t]
    r = [i for i in idx if X[i][f] > t]
    return ("node", f, t, build(X, y, l, feats, depth - 1),
            build(X, y, r, feats, depth - 1))


def prob(tree, x):
    while tree[0] == "node":
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree[1]


def used(tree, s):
    if tree[0] == "node":
        s.add(tree[1])
        used(tree[3], s)
        used(tree[4], s)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    row_i = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    inputs = [i for i in range(len(header)) if i not in goals and i not in ignore]
    raw = [[num(r[i]) if i < len(r) else None for i in range(len(header))] for r in rows]
    med = {}
    for c in inputs:
        v = sorted(r[c] for r in raw if r[c] is not None)
        med[c] = v[len(v) // 2] if v else 0.0
    X = [[(r[c] if r[c] is not None else med[c]) for c in inputs] for r in raw]
    names = [header[c] for c in inputs]
    gcols = [header.index("Is_LM+"), header.index("Is_FE+")]
    Y = [[(1 if (r[g] or 0) >= 0.5 else 0) for r in raw] for g in gcols]
    nf = len(inputs)
    allidx = list(range(len(X)))
    trees = [build(X, y, allidx, list(range(nf)), 6) for y in Y]

    x0 = X[row_i]
    actual = [Y[k][row_i] for k in range(2)]
    print("Row %d: Is_LM+=%d Is_FE+=%d" % (row_i, actual[0], actual[1]))

    def flagged(x):
        return any(prob(t, x) >= 0.5 for t in trees)

    if not any(actual):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    print("Model predicts flagged: %s" % flagged(x0))

    mean = [sum(x[f] for x in X) / len(X) for f in range(nf)]
    sd = [(sum((x[f] - mean[f]) ** 2 for x in X) / len(X)) ** 0.5 or 1.0 for f in range(nf)]

    s = set()
    for t in trees:
        used(t, s)
    feats = sorted(s)
    cand = {}
    for f in feats:
        vals = sorted(set(x[f] for x in X))
        step = max(1, len(vals) // 40)
        cs = set(vals[::step])
        cs.add(0.0)
        cs.discard(x0[f])
        cand[f] = sorted(cs)

    def cost(ch):
        return sum(abs(v - x0[f]) / sd[f] for f, v in ch.items()) + 0.01 * len(ch)

    best = None
    for f in feats:
        for v in cand[f]:
            x = list(x0)
            x[f] = v
            if not flagged(x):
                ch = {f: v}
                c = cost(ch)
                if best is None or c < best[0]:
                    best = (c, ch)
    if best is None:
        top = feats[:14]
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                fa, fb = top[a], top[b]
                for va in cand[fa]:
                    for vb in cand[fb]:
                        x = list(x0)
                        x[fa] = va
                        x[fb] = vb
                        if not flagged(x):
                            ch = {fa: va, fb: vb}
                            c = cost(ch)
                            if best is None or c < best[0]:
                                best = (c, ch)
    if best is None:
        # fallback: nearest unflagged row, copy differing used features
        bd = None
        for j, x in enumerate(X):
            if Y[0][j] == 0 and Y[1][j] == 0:
                d = sum(abs(x[f] - x0[f]) / sd[f] for f in feats)
                if bd is None or d < bd[0]:
                    bd = (d, j)
        if bd:
            x = X[bd[1]]
            ch = {f: x[f] for f in feats if x[f] != x0[f]}
            best = (cost(ch), ch)
        else:
            best = (0, {})

    changes = {}
    for f, v in best[1].items():
        v = int(v) if float(v).is_integer() else round(v, 4)
        changes[names[f]] = v
        old = x0[f]
        old = int(old) if float(old).is_integer() else old
        print("Change %s: %s -> %s" % (names[f], old, v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
