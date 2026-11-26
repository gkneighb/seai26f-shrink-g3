import sys, csv, json
import numpy as np
from itertools import combinations
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_num(v):
    try:
        return float(v)
    except ValueError:
        return np.nan


def prep(header, rows):
    inputs = [h for h in header if h not in GOALS and not h.endswith("X")
              and h[:1].isupper()]
    idx = [header.index(h) for h in inputs]
    X = np.array([[to_num(r[i]) for i in idx] for r in rows], float)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    Y = np.array([[to_num(r[header.index(g)]) for g in GOALS] for r in rows])
    Y = np.nan_to_num(Y).astype(int)
    return inputs, X, Y


def risk(models, X):
    return np.max([m.predict_proba(X)[:, list(m.classes_).index(1)]
                   if 1 in m.classes_ else np.zeros(len(X)) for m in models], axis=0)


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    inputs, X, Y = prep(header, rows)
    models = [RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1,
                                     min_samples_leaf=2).fit(X, Y[:, k])
              for k in range(len(GOALS))]
    x0 = X[row].copy()
    print(f"Row {row}: Is_LM+={Y[row,0]}, Is_FE+={Y[row,1]}")
    if Y[row].sum() == 0:
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    cur = float(risk(models, x0[None])[0])
    thr = min(0.5, cur * 0.8) if cur < 0.5 else 0.5
    thr = thr if thr < 0.5 else 0.499
    print(f"Model risk now {cur:.2f}; target below {thr:.2f}")
    std = X.std(axis=0)
    std[std == 0] = 1
    cands = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) > 40:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 40)))
            u = np.unique(np.round(u))if np.all(X[:, j] == np.round(X[:, j])) else u
        u = u[u != x0[j]]
        cands.append(u)

    def cost(x):
        d = np.abs(x - x0) / std
        return d.sum()

    best = None
    # single feature
    for j in range(X.shape[1]):
        if len(cands[j]) == 0:
            continue
        T = np.tile(x0, (len(cands[j]), 1))
        T[:, j] = cands[j]
        ok = risk(models, T) < thr
        for t in T[ok]:
            c = cost(t)
            if best is None or c < best[0]:
                best = (c, t)
    # pairs
    if best is None:
        imp = np.mean([m.feature_importances_ for m in models], axis=0)
        top = [j for j in np.argsort(-imp)[:12] if len(cands[j])]
        for a, b in combinations(top, 2):
            ca, cb = cands[a][:: max(1, len(cands[a]) // 15)], cands[b][:: max(1, len(cands[b]) // 15)]
            T = np.tile(x0, (len(ca) * len(cb), 1))
            T[:, a] = np.repeat(ca, len(cb))
            T[:, b] = np.tile(cb, len(ca))
            ok = risk(models, T) < thr
            for t in T[ok]:
                c = cost(t)
                if best is None or c < best[0]:
                    best = (c, t)
    # greedy
    if best is None:
        x = x0.copy()
        for _ in range(10):
            bestj = None
            for j in range(X.shape[1]):
                if len(cands[j]) == 0:
                    continue
                T = np.tile(x, (len(cands[j]), 1))
                T[:, j] = cands[j]
                r = risk(models, T)
                k = int(np.argmin(r))
                if bestj is None or r[k] < bestj[0]:
                    bestj = (r[k], T[k])
            if bestj is None:
                break
            x = bestj[1]
            if bestj[0] < thr:
                break
        best = (cost(x), x)
    x = best[1]
    changes = {}
    for j, name in enumerate(inputs):
        if x[j] != x0[j]:
            v = float(x[j])
            changes[name] = int(v) if v == int(v) else round(v, 3)
            print(f"Change {name}: {x0[j]:g} -> {changes[name]}")
    print(f"Predicted risk after change: {float(risk(models, x[None])[0]):.2f}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
