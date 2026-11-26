import sys
import json

from ask1 import load
from ask2 import to_num, GOALS


def feat_cols(rows):
    return [c for c in rows[0].keys()
            if c and c not in GOALS and c[-1] not in "X+-" and c[0].isupper()]


def gini(k, n):
    if n == 0:
        return 0.0
    p = k / n
    return 2 * p * (1 - p)


def build(X, y, idx, cols, depth, maxd=5, minleaf=5):
    n = len(idx)
    k = sum(y[i] for i in idx)
    node = {"p": k / n if n else 0.0}
    if depth >= maxd or n < 2 * minleaf or k == 0 or k == n:
        return node
    best = None
    base = gini(k, n)
    for c in cols:
        vals = sorted(set(X[i][c] for i in idx if X[i][c] is not None))
        if len(vals) < 2:
            continue
        if len(vals) > 20:
            vals = sorted(set(vals[int(j * (len(vals) - 1) / 19)] for j in range(20)))
        for t in vals[:-1]:
            ln = lk = 0
            for i in idx:
                v = X[i][c]
                if v is not None and v <= t:
                    ln += 1
                    lk += y[i]
            rn, rk = n - ln, k - lk
            if ln < minleaf or rn < minleaf:
                continue
            gain = base - (ln * gini(lk, ln) + rn * gini(rk, rn)) / n
            if best is None or gain > best[0]:
                best = (gain, c, t)
    if best is None or best[0] <= 1e-9:
        return node
    _, c, t = best
    L = [i for i in idx if X[i][c] is not None and X[i][c] <= t]
    R = [i for i in idx if not (X[i][c] is not None and X[i][c] <= t)]
    node.update({"c": c, "t": t,
                 "l": build(X, y, L, cols, depth + 1, maxd, minleaf),
                 "r": build(X, y, R, cols, depth + 1, maxd, minleaf)})
    return node


def predict(node, x):
    while "c" in node:
        v = x.get(node["c"])
        node = node["l"] if (v is not None and v <= node["t"]) else node["r"]
    return node["p"]


def used_cols(node, s):
    if "c" in node:
        s.add(node["c"])
        used_cols(node["l"], s)
        used_cols(node["r"], s)
    return s


def probs(trees, x):
    return [predict(t, x) for t in trees]


def main():
    rows = load(sys.argv[1])
    row = int(sys.argv[2])
    cols = feat_cols(rows)
    X = [{c: to_num(r.get(c)) for c in cols} for r in rows]
    trees = []
    for g in GOALS:
        y = []
        idx = []
        for i, r in enumerate(rows):
            v = to_num(r.get(g))
            y.append(v if v is not None else 0)
            if v is not None:
                idx.append(i)
        trees.append(build(X, y, idx, cols, 0) if idx else {"p": 0.0})
    x = X[row]
    cur = probs(trees, x)
    thr = min(0.5, max(cur))
    print(f"Row {row}: current estimated smell probabilities "
          f"LM={cur[0]:.2f}, FE={cur[1]:.2f}")

    def ok(xx):
        return all(p < thr for p in probs(trees, xx))

    used = set()
    for t in trees:
        used_cols(t, used)
    used = sorted(used)
    rng = {}
    cand = {}
    for c in used:
        vals = sorted(set(v[c] for v in X if v[c] is not None))
        if not vals:
            continue
        rng[c] = (vals[-1] - vals[0]) or 1.0
        if len(vals) > 25:
            vals = sorted(set(vals[int(j * (len(vals) - 1) / 24)] for j in range(25)))
        cand[c] = [v for v in vals if x[c] is None or v != x[c]]
    best = None
    if cur[0] >= thr and cur[1] >= thr or max(cur) >= thr or True:
        for c in cand:
            for v in cand[c]:
                xx = dict(x)
                xx[c] = v
                if ok(xx):
                    cost = abs(v - (x[c] if x[c] is not None else 0)) / rng[c]
                    if best is None or cost < best[0]:
                        best = (cost, {c: v})
        if best is None:
            cl = list(cand)
            for a in range(len(cl)):
                for b in range(a + 1, len(cl)):
                    for va in cand[cl[a]]:
                        for vb in cand[cl[b]]:
                            xx = dict(x)
                            xx[cl[a]] = va
                            xx[cl[b]] = vb
                            if ok(xx):
                                cost = sum(abs(v - (x[c] or 0)) / rng[c]
                                           for c, v in ((cl[a], va), (cl[b], vb)))
                                if best is None or cost < best[0]:
                                    best = (cost, {cl[a]: va, cl[b]: vb})
    changes = {}
    if best:
        for c, v in best[1].items():
            changes[c] = int(v) if v == int(v) else v
        print("Smallest change that un-flags it (both Is_LM+ and Is_FE+ -> 0):")
        for c, v in changes.items():
            print(f"  {c}: {rows[row].get(c)} -> {v}")
    else:
        print("No small change found in the metrics that un-flags this method.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
