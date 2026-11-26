import sys
import json
import itertools

import numpy as np

from ask1 import load
from ask2 import build, to_num


def fmt(v):
    v = float(v)
    return int(v) if v.is_integer() else round(v, 4)


def fit_models(X, rows, goals, get, target):
    from sklearn.ensemble import RandomForestClassifier
    models = []
    for g in goals:
        tr = [i for i in range(len(rows))
              if i != target and to_num(get(rows[i], g)) is not None]
        y = [1 if to_num(get(rows[i], g)) > 0 else 0 for i in tr]
        if len(set(y)) < 2:
            models.append((None, float(y[0]) if y else 0.0))
            continue
        m = RandomForestClassifier(n_estimators=200, random_state=0,
                                   min_samples_leaf=2, class_weight="balanced")
        m.fit(X[tr], y)
        models.append((m, None))
    return models


def probs(models, Z):
    out = np.zeros((len(Z), len(models)))
    for k, (m, c) in enumerate(models):
        if m is None:
            out[:, k] = c
        else:
            ci = list(m.classes_).index(1)
            out[:, k] = m.predict_proba(Z)[:, ci]
    return out.max(axis=1) if len(models) else np.zeros(len(Z))


def cands(col, cur):
    u = np.unique(col)
    if len(u) > 20:
        u = np.unique(np.concatenate([np.quantile(col, np.linspace(0, 1, 20)), [col.min()]]))
        u = np.unique(np.round(u, 6))
    return [float(v) for v in u if v != cur]


def solve(path, row):
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    X = np.asarray(X, float)
    n = len(rows)
    if not (0 <= row < n) or not feats:
        return {}, "Row not found."
    models = fit_models(X, rows, goals, get, row)
    x0 = X[row].copy()
    cur = float(probs(models, x0[None, :])[0])
    if cur < 0.5:
        return {}, f"Model already sees no smell (max prob {cur:.2f}); no change needed."
    rngs = {j: (X[:, j].max() - X[:, j].min()) or 1.0 for j in range(len(feats))}
    skip = {j for j, f in enumerate(feats) if f.startswith("IsStatic")}
    usable = [j for j in range(len(feats)) if j not in skip and rngs[j] > 0 and X[:, j].max() != X[:, j].min()]
    cl = {j: cands(X[:, j], x0[j]) for j in usable}

    best = None
    for j in usable:
        if not cl[j]:
            continue
        Z = np.tile(x0, (len(cl[j]), 1))
        Z[:, j] = cl[j]
        p = probs(models, Z)
        for v, pp in zip(cl[j], p):
            if pp < 0.5:
                cost = abs(v - x0[j]) / rngs[j]
                if best is None or cost < best[0]:
                    best = (cost, {j: v}, pp)
    if best is None:
        # pairs among most influential features
        imp = np.zeros(len(feats))
        for m, _ in models:
            if m is not None:
                imp += m.feature_importances_
        top = [j for j in np.argsort(-imp) if j in cl and cl[j]][:8]
        fallback = None
        for a, b in itertools.combinations(top, 2):
            pairs = list(itertools.product(cl[a][:15], cl[b][:15]))
            Z = np.tile(x0, (len(pairs), 1))
            for k, (va, vb) in enumerate(pairs):
                Z[k, a] = va
                Z[k, b] = vb
            p = probs(models, Z)
            for (va, vb), pp in zip(pairs, p):
                cost = abs(va - x0[a]) / rngs[a] + abs(vb - x0[b]) / rngs[b]
                if pp < 0.5 and (best is None or cost < best[0]):
                    best = (cost, {a: va, b: vb}, pp)
                if fallback is None or pp < fallback[2]:
                    fallback = (cost, {a: va, b: vb}, pp)
        if best is None:
            best = fallback
    if best is None:
        return {}, "No change found."
    ch = {feats[j]: fmt(v) for j, v in best[1].items()}
    msg = (f"Current max smell probability {cur:.2f}; after the change "
           f"it is about {best[2]:.2f}.")
    return ch, msg, {feats[j]: fmt(x0[j]) for j in best[1]}


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    res = solve(path, row)
    ch, msg = res[0], res[1]
    print(f"Smallest change to un-flag row {row}:")
    print(msg)
    if ch:
        old = res[2]
        for c, v in ch.items():
            print(f"  {c}: {old[c]} -> {v}")
        print("Estimated from a model of Is_LM+ / Is_FE+; apply by refactoring (e.g. extract methods).")
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
