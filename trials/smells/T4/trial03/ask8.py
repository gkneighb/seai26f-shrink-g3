import sys
import json

from ask1 import load
from ask2 import build


def fit_models(X, G, train, exclude):
    from sklearn.ensemble import RandomForestClassifier
    idx = [k for k in train if k != exclude]
    models = []
    for j in range(G.shape[1]):
        y = (G[idx, j] > 0.5).astype(int)
        if len(y) and y.min() != y.max():
            clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                         class_weight="balanced", n_jobs=-1,
                                         min_samples_leaf=2)
            clf.fit(X[idx], y)
            models.append(clf)
        else:
            models.append(None)
    return models


def risk(models, M):
    import numpy as np
    r = np.zeros(len(M))
    for m in models:
        if m is not None:
            r = np.maximum(r, m.predict_proba(M)[:, 1])
    return r


def candidates(col, cur):
    import numpy as np
    u = np.unique(col)
    if len(u) > 40:
        u = np.unique(np.concatenate([np.quantile(col, np.linspace(0, 1, 41)), [0.0]]))
    return [float(v) for v in u if v != cur]


def fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 4)


def analyse(path, row):
    import numpy as np
    header, rows = load(path)
    goals, X, G, train, test = build(header, rows)
    numeric = [i for i, h in enumerate(header)
               if h[:1].isupper() and i not in goals and not h.endswith("X")]
    names = [header[c] for c in numeric]
    models = fit_models(X, G, train if train else list(range(len(rows))), row)
    base = X[row].copy()
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    cur_risk = float(risk(models, base[None, :])[0])
    if cur_risk < 0.5:
        return {}, cur_risk, cur_risk, names

    changes = {}
    cur = base.copy()
    for _ in range(4):
        best = None  # (feasible, cost, risk, j, v)
        for j in range(X.shape[1]):
            if j in changes:
                continue
            cands = candidates(X[:, j], cur[j])
            if not cands:
                continue
            M = np.tile(cur, (len(cands), 1))
            M[:, j] = cands
            r = risk(models, M)
            for v, rv in zip(cands, r):
                cost = abs(v - base[j]) / sd[j]
                if rv < 0.5:
                    key = (0, cost, rv)
                else:
                    key = (1, rv, cost)
                if best is None or key < best[0]:
                    best = (key, j, v, rv)
        if best is None:
            break
        _, j, v, rv = best
        changes[j] = v
        cur[j] = v
        if rv < 0.5:
            break
    final = float(risk(models, cur[None, :])[0])
    # prune unnecessary changes
    for j in list(changes):
        t = cur.copy()
        t[j] = base[j]
        if float(risk(models, t[None, :])[0]) < 0.5:
            cur = t
            del changes[j]
    final = float(risk(models, cur[None, :])[0])
    return {names[j]: fmt(v) for j, v in changes.items()}, cur_risk, final, names


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    changes, before, after, names = analyse(path, row)
    print(f"Row {row}: modelled smell probability (max of Is_LM+, Is_FE+) is {before:.2f}.")
    if not changes:
        print("No change needed according to the model." if before < 0.5
              else "No input change found that the model predicts would un-flag it.")
    else:
        print("Smallest change found that the model predicts un-flags it "
              f"(probability {after:.2f}):")
        for k, v in changes.items():
            print(f"  set {k} to {v}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
