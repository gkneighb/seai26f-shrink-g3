import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


def gini(p, n):
    return 0.0 if n == 0 else 2 * (p / n) * (1 - p / n)


def build(X, y, idx, depth, max_depth=7, min_leaf=4):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    prob = (pos + 1) / (n + 2)
    if depth >= max_depth or n < 2 * min_leaf or pos == 0 or pos == n:
        return prob
    base = gini(pos, n) * n
    best = None
    for f in range(len(X[0])):
        order = sorted(idx, key=lambda i: X[i][f])
        lp = 0
        for k in range(1, n):
            lp += y[order[k - 1]]
            a, b = X[order[k - 1]][f], X[order[k]][f]
            if a == b or k < min_leaf or n - k < min_leaf:
                continue
            score = gini(lp, k) * k + gini(pos - lp, n - k) * (n - k)
            if best is None or score < best[0]:
                best = (score, f, (a + b) / 2)
    if best is None or best[0] >= base - 1e-9:
        return prob
    _, f, t = best
    left = [i for i in idx if X[i][f] <= t]
    right = [i for i in idx if X[i][f] > t]
    return (f, t, build(X, y, left, depth + 1, max_depth, min_leaf),
            build(X, y, right, depth + 1, max_depth, min_leaf))


def predict(tree, x):
    while isinstance(tree, tuple):
        f, t, l, r = tree
        tree = l if x[f] <= t else r
    return tree


def main():
    path = sys.argv[1]
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    gnames = [header[i] for i in goals]

    def is_unknown(r):
        return all(r[g].strip() == "?" for g in goals)

    targets = [i for i, r in enumerate(data) if is_unknown(r)]
    for a in sys.argv[2:]:
        try:
            k = int(a)
            if 0 <= k < len(data) and k not in targets:
                targets.append(k)
        except ValueError:
            pass
    tset = set(targets)

    # imputation medians
    med = {}
    for f in feats:
        vals = sorted(v for v in (num(r[f]) for r in data) if v is not None)
        med[f] = vals[len(vals) // 2] if vals else 0.0

    def vec(r):
        out = []
        for f in feats:
            v = num(r[f]) if f < len(r) else None
            out.append(med[f] if v is None else v)
        return out

    X = [vec(r) for r in data]
    guesses = {}
    print("Guess for new methods: 1 = has smell, 0 = no smell")
    models = {}
    for g, name in zip(goals, gnames):
        train = [i for i, r in enumerate(data)
                 if i not in tset and num(r[g]) is not None]
        y = {i: 1 if num(data[i][g]) >= 0.5 else 0 for i in train}
        if train:
            yy = [y.get(i, 0) for i in range(len(data))]
            models[name] = build(X, yy, train, 0)
        else:
            models[name] = 0.0
    for t in targets:
        res = {}
        for name in gnames:
            p = predict(models[name], X[t])
            res[name] = 1 if p >= 0.5 else 0
        guesses[str(t)] = res
        lm = res.get("Is_LM+", 0)
        fe = res.get("Is_FE+", 0)
        label = ("both" if lm and fe else "long method" if lm
                 else "feature envy" if fe else "neither")
        print(f"row {t}: {label}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
