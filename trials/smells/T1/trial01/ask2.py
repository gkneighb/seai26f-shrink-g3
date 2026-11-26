import sys, csv, json, random, math

GOALS = ["Is_LM+", "Is_FE+"]


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    lv = v.lower()
    if lv in ("true", "yes"):
        return 1.0
    if lv in ("false", "no"):
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def gini(p, n):
    return 0 if n == 0 else 2 * p / n * (1 - p / n)


def build(X, y, idx, depth, feats, rnd, maxd=9, minleaf=2):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    if depth >= maxd or n < 2 * minleaf or pos == 0 or pos == n:
        return pos / n if n else 0.0
    nf = max(1, int(math.sqrt(len(feats))))
    cand = rnd.sample(feats, nf)
    best = None
    base = gini(pos, n) * n
    for f in cand:
        order = sorted(idx, key=lambda i: X[i][f])
        lp = 0
        for k in range(n - 1):
            lp += y[order[k]]
            a, b = X[order[k]][f], X[order[k + 1]][f]
            if a == b or k + 1 < minleaf or n - k - 1 < minleaf:
                continue
            score = gini(lp, k + 1) * (k + 1) + gini(pos - lp, n - k - 1) * (n - k - 1)
            if best is None or score < best[0]:
                best = (score, f, (a + b) / 2)
    if best is None or best[0] >= base - 1e-12:
        return pos / n
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    if not L or not R:
        return pos / n
    return (f, t, build(X, y, L, depth + 1, feats, rnd, maxd, minleaf),
            build(X, y, R, depth + 1, feats, rnd, maxd, minleaf))


def predict_tree(t, x):
    while isinstance(t, tuple):
        t = t[2] if x[t[0]] <= t[1] else t[3]
    return t


def forest(X, y, ntrees=30, seed=1):
    rnd = random.Random(seed)
    n = len(X)
    feats = list(range(len(X[0])))
    trees = []
    for _ in range(ntrees):
        idx = [rnd.randrange(n) for _ in range(n)]
        trees.append(build(X, y, idx, 0, feats, rnd))
    return trees


def main():
    path = sys.argv[1]
    forced = set(int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit())
    header, rows = load(path)
    gi = [header.index(g) for g in GOALS]
    fi = [i for i, h in enumerate(header) if i not in gi and not h.endswith("X")]
    cols = [[to_num(r[i]) if i < len(r) else None for r in rows] for i in fi]
    med = []
    for c in cols:
        vals = sorted(v for v in c if v is not None)
        med.append(vals[len(vals) // 2] if vals else 0.0)
    X = [[(cols[j][k] if cols[j][k] is not None else med[j]) for j in range(len(fi))]
         for k in range(len(rows))]
    goals = [[to_num(r[g]) if g < len(r) else None for g in gi] for r in rows]

    targets = [k for k in range(len(rows))
               if k in forced or all(g is None for g in goals[k])]
    tset = set(targets)
    train = [k for k in range(len(rows)) if k not in tset and all(g is not None for g in goals[k])]

    guesses = {}
    for k in targets:
        guesses[str(k)] = {}
    print("Guesses for new methods (1 = has smell):")
    if train and X:
        Xt = [X[k] for k in train]
        for gj, g in enumerate(GOALS):
            yt = [1 if goals[k][gj] >= 0.5 else 0 for k in train]
            if sum(yt) == 0 or sum(yt) == len(yt):
                for k in targets:
                    guesses[str(k)][g] = yt[0] if yt else 0
                continue
            trees = forest(Xt, yt, seed=gj + 1)
            for k in targets:
                p = sum(predict_tree(t, X[k]) for t in trees) / len(trees)
                guesses[str(k)][g] = 1 if p >= 0.5 else 0
    else:
        for k in targets:
            for g in GOALS:
                guesses[str(k)][g] = 0
    for k in targets:
        lm = guesses[str(k)][GOALS[0]]
        fe = guesses[str(k)][GOALS[1]]
        label = "both" if lm and fe else "long method" if lm else "feature envy" if fe else "neither"
        print(f"row {k}: {label}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
