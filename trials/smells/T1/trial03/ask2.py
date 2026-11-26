import sys
import csv
import json
import random
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def tonum(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def build_tree(X, y, idx, depth, feats_n, rng, max_depth=8, min_leaf=3):
    vals = [y[i] for i in idx]
    mean = sum(vals) / len(vals)
    if depth >= max_depth or len(idx) < 2 * min_leaf or min(vals) == max(vals):
        return mean
    nf = len(X[0])
    feats = rng.sample(range(nf), min(feats_n, nf))
    best = None
    total = sum(vals)
    n = len(idx)
    for f in feats:
        order = sorted(idx, key=lambda i: X[i][f])
        left_sum = 0.0
        for k in range(n - 1):
            i = order[k]
            left_sum += y[i]
            nl = k + 1
            if X[order[k]][f] == X[order[k + 1]][f]:
                continue
            if nl < min_leaf or n - nl < min_leaf:
                continue
            rs = total - left_sum
            score = left_sum * left_sum / nl + rs * rs / (n - nl)
            if best is None or score > best[0]:
                best = (score, f, (X[order[k]][f] + X[order[k + 1]][f]) / 2)
    if best is None:
        return mean
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    if not L or not R:
        return mean
    return (f, t,
            build_tree(X, y, L, depth + 1, feats_n, rng, max_depth, min_leaf),
            build_tree(X, y, R, depth + 1, feats_n, rng, max_depth, min_leaf))


def predict_tree(t, x):
    while isinstance(t, tuple):
        f, th, l, r = t
        t = l if x[f] <= th else r
    return t


def train_forest(X, y, n_trees=40, seed=1):
    rng = random.Random(seed)
    n = len(X)
    feats_n = max(1, int(math.sqrt(len(X[0]))))
    trees = []
    for _ in range(n_trees):
        idx = [rng.randrange(n) for _ in range(n)]
        trees.append(build_tree(X, y, idx, 0, feats_n, rng))
    return trees


def predict_forest(trees, x):
    return sum(predict_tree(t, x) for t in trees) / len(trees)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_cols = [i for i, h in enumerate(header)
                 if i not in goal_cols and h[:1].isupper() and not h.endswith("X")]

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [r for r, row in enumerate(rows)
                   if goal_cols and all(row[g].strip() == "?" for g in goal_cols)]
    tset = set(targets)

    raw = [[tonum(row[c]) if c < len(row) else None for c in feat_cols] for row in rows]
    meds = []
    for j in range(len(feat_cols)):
        col = sorted(r[j] for r in raw if r[j] is not None)
        meds.append(col[len(col) // 2] if col else 0.0)
    Xall = [[(v if v is not None else meds[j]) for j, v in enumerate(r)] for r in raw]

    guesses = {}
    models = {}
    for g in goal_cols:
        Xt, yt = [], []
        for r, row in enumerate(rows):
            if r in tset:
                continue
            v = tonum(row[g]) if g < len(row) else None
            if v is None:
                continue
            Xt.append(Xall[r])
            yt.append(v)
        if Xt and feat_cols:
            models[g] = train_forest(Xt, yt)
        else:
            models[g] = None
        base = sum(yt) / len(yt) if yt else 0.5
        models[g] = (models[g], base)

    for r in targets:
        guesses[str(r)] = {}
        for g in goal_cols:
            m, base = models[g]
            p = predict_forest(m, Xall[r]) if m else base
            guesses[str(r)][header[g]] = round(p, 4)

    print("Guesses (probability the method has each smell; Is_LM+ = long method, Is_FE+ = feature envy):")
    for r in targets:
        parts = []
        for h, p in guesses[str(r)].items():
            label = "likely" if p >= 0.5 else "unlikely"
            parts.append("%s=%.2f (%s)" % (h, p, label))
        print("row %d: %s" % (r, ", ".join(parts)))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
