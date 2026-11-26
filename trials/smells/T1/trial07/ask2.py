import sys, csv, json, random, math

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def build(X, y, idx, depth, feats, rng, cands):
    ys = [y[i] for i in idx]
    mean = sum(ys) / len(ys)
    if depth == 0 or len(idx) < 6 or mean in (0.0, 1.0):
        return mean
    nf = max(1, int(math.sqrt(len(feats))))
    best = None
    n = len(idx)
    for f in rng.sample(feats, nf):
        for t in cands[f]:
            ln = lp = 0
            for i in idx:
                if X[i][f] <= t:
                    ln += 1
                    lp += y[i]
            rn = n - ln
            if ln < 2 or rn < 2:
                continue
            rp = sum(ys) - lp
            pl, pr = lp / ln, rp / rn
            g = ln * pl * (1 - pl) + rn * pr * (1 - pr)
            if best is None or g < best[0]:
                best = (g, f, t)
    if best is None:
        return mean
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    return (f, t, build(X, y, L, depth - 1, feats, rng, cands),
            build(X, y, R, depth - 1, feats, rng, cands))


def predict_tree(t, x):
    while isinstance(t, tuple):
        t = t[2] if x[t[0]] <= t[1] else t[3]
    return t


def forest(X, y, ntrees=40, depth=7, seed=1):
    rng = random.Random(seed)
    nfe = len(X[0])
    cands = []
    for f in range(nfe):
        vals = sorted(set(r[f] for r in X))
        if len(vals) > 12:
            vals = [vals[int(len(vals) * q / 13)] for q in range(1, 13)]
            vals = sorted(set(vals))
        cands.append(vals[:-1] if len(vals) > 1 else [])
    trees = []
    n = len(X)
    for _ in range(ntrees):
        idx = [rng.randrange(n) for _ in range(n)]
        trees.append(build(X, y, idx, depth, list(range(nfe)), rng, cands))
    return trees


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = [header.index(g) for g in GOALS]
    fi = [i for i, h in enumerate(header)
          if h not in GOALS and not h.endswith("X") and h[:1].isupper()]
    only = set(int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit())

    def unknown(r):
        return all(r[i].strip() == "?" for i in gi)

    targets = [k for k, r in enumerate(rows) if (k in only if only else unknown(r))]
    tset = set(targets)

    med = []
    for f in fi:
        vs = sorted(v for v in (num(r[f]) for r in rows if f < len(r)) if v is not None)
        med.append(vs[len(vs) // 2] if vs else 0.0)

    def feat(r):
        out = []
        for j, f in enumerate(fi):
            v = num(r[f]) if f < len(r) else None
            out.append(med[j] if v is None else v)
        return out

    allX = [feat(r) for r in rows]
    guesses = {}
    for g, c in zip(GOALS, gi):
        tr = [k for k, r in enumerate(rows)
              if k not in tset and num(r[c]) is not None]
        preds = {}
        if len(tr) >= 2:
            X = [allX[k] for k in tr]
            y = [1.0 if num(rows[k][c]) >= 0.5 else 0.0 for k in tr]
            trees = forest(X, y)
            for k in targets:
                preds[k] = sum(predict_tree(t, allX[k]) for t in trees) / len(trees)
        else:
            for k in targets:
                preds[k] = 0.0
        for k in targets:
            guesses.setdefault(str(k), {})[g] = round(preds[k], 4)

    for k in targets:
        p = guesses[str(k)]
        lm, fe = p[GOALS[0]] >= 0.5, p[GOALS[1]] >= 0.5
        v = "both" if lm and fe else "long method" if lm else "feature envy" if fe else "neither"
        print("row %d: long method p=%.2f, feature envy p=%.2f -> %s"
              % (k, p[GOALS[0]], p[GOALS[1]], v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
