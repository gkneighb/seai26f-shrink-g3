import sys
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load
from ask2 import build


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def fit_models(header, X, Y, goals, n):
    models = []
    for k, gi in enumerate(goals):
        if not header[gi].endswith("+"):
            continue
        tr = [i for i in range(len(X)) if i != n and not np.isnan(Y[i, k])]
        if not tr:
            continue
        y = (Y[tr, k] > 0.5).astype(int)
        if len(set(y)) < 2:
            models.append((header[gi], None, int(y[0])))
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", n_jobs=1)
        clf.fit(X[tr], y)
        models.append((header[gi], clf, None))
    return models


def probs(models, M):
    out = np.zeros((len(M), len(models)))
    for j, (_, clf, const) in enumerate(models):
        if clf is None:
            out[:, j] = const
        else:
            cl = list(clf.classes_)
            out[:, j] = clf.predict_proba(M)[:, cl.index(1)] if 1 in cl else 0.0
    return out


def find_changes(header, rows, n):
    goals, X, Y = build(header, rows)
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith("X")
             and not h.endswith("+") and not h.endswith("-")]
    models = fit_models(header, X, Y, goals, n)
    if not models:
        return {}, None, None
    x0 = X[n].copy()
    std = X.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    p0 = probs(models, x0[None, :])[0]
    if p0.max() < 0.5:
        return {}, p0, p0
    cur = x0.copy()
    changed = {}
    p = p0
    for _ in range(6):
        best = None
        for f in range(X.shape[1]):
            if f in changed:
                continue
            col = X[:, f]
            vals = np.unique(col)
            if len(vals) > 40:
                vals = np.unique(np.quantile(col, np.linspace(0, 1, 41)))
            vals = vals[vals != cur[f]]
            if len(vals) == 0:
                continue
            M = np.repeat(cur[None, :], len(vals), axis=0)
            M[:, f] = vals
            P = probs(models, M)
            mx = P.max(axis=1)
            for v, m in zip(vals, mx):
                cost = abs(v - x0[f]) / std[f]
                ok = m < 0.5
                key = (0 if ok else 1, cost if ok else m, cost)
                if best is None or key < best[0]:
                    best = (key, f, v, m)
        if best is None:
            break
        _, f, v, m = best
        cur[f] = v
        changed[f] = v
        p = probs(models, cur[None, :])[0]
        if m < 0.5:
            break
    res = {header[feats[f]]: fmt(v) for f, v in changed.items()}
    return res, p0, p


def main():
    header, rows = load(sys.argv[1])
    n = int(sys.argv[2])
    res, p0, p1 = find_changes(header, rows, n)
    if p0 is None:
        print("Not enough labelled data to model the smells.")
    elif not res:
        print(f"Row {n} is not predicted as smelly by the model; no change needed.")
    else:
        print(f"Row {n}: smallest suggested change to un-flag it (both Is_LM+ and Is_FE+ to 0):")
        idx = {h: i for i, h in enumerate(header)}
        for c, v in res.items():
            print(f"  {c}: {rows[n][idx[c]]} -> {v}")
        print(f"Model smell probability before: {np.round(p0, 2).tolist()}, after: {np.round(p1, 2).tolist()}")
        if p1.max() >= 0.5:
            print("Warning: even with these changes the model still leans toward flagging.")
    print("RESULT " + json.dumps({"changes": res}))


if __name__ == "__main__":
    main()
