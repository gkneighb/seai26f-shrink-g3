import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load, to_num
from ask2 import GOALS, feature_names, build_matrix, has_known


def fit_models(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    train = [i for i, r in enumerate(rows) if has_known(r, idx, goals)]
    models = {}
    for g in goals:
        if not train:
            continue
        y = np.array([1 if to_num(rows[i][idx[g]]) > 0 else 0 for i in train])
        if len(set(y.tolist())) < 2:
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced",
                                     min_samples_leaf=2, n_jobs=-1)
        clf.fit(X[train], y)
        models[g] = clf
    return feats, X, models


def probs(models, x):
    out = {}
    for g, m in models.items():
        out[g] = float(m.predict_proba(x.reshape(1, -1))[0][list(m.classes_).index(1)])
    return out


def probs_batch(models, M):
    tot = np.zeros(len(M))
    mx = np.zeros(len(M))
    for g, m in models.items():
        p = m.predict_proba(M)[:, list(m.classes_).index(1)]
        tot += p
        mx = np.maximum(mx, p)
    return tot, mx


def candidates(X, j, cur):
    vals = np.unique(X[:, j])
    if len(vals) > 60:
        vals = np.unique(np.concatenate([np.quantile(X[:, j], np.linspace(0, 1, 61)),
                                         [0.0]]))
    return [float(v) for v in vals if v != cur]


def search(feats, X, models, row):
    x0 = X[row].copy()
    sd = X.std(0)
    sd[sd == 0] = 1.0
    if not models:
        return {}
    p0 = probs(models, x0)
    thr = 0.5
    if max(p0.values()) < 0.5:
        thr = 0.5 * max(p0.values())
    if max(p0.values()) < 0.5 and False:
        return {}
    # single-feature changes
    best = None
    for j in range(len(feats)):
        cands = candidates(X, j, x0[j])
        if not cands:
            continue
        M = np.tile(x0, (len(cands), 1))
        M[:, j] = cands
        _, mx = probs_batch(models, M)
        for c, m in zip(cands, mx):
            if m < thr:
                cost = abs(c - x0[j]) / sd[j]
                if best is None or cost < best[0]:
                    best = (cost, j, c)
    if best:
        return {feats[best[1]]: best[2]}
    # greedy multi-feature
    x = x0.copy()
    changes = {}
    for _ in range(6):
        cur_tot, cur_mx = probs_batch(models, x.reshape(1, -1))
        pick = None
        for j in range(len(feats)):
            if j in changes:
                continue
            cands = candidates(X, j, x[j])
            if not cands:
                continue
            M = np.tile(x, (len(cands), 1))
            M[:, j] = cands
            tot, mx = probs_batch(models, M)
            for c, t, m in zip(cands, tot, mx):
                gain = cur_tot[0] - t
                if gain <= 0:
                    continue
                cost = abs(c - x0[j]) / sd[j] + 0.1
                r = gain / cost
                if pick is None or r > pick[0]:
                    pick = (r, j, c, m)
        if pick is None:
            break
        _, j, c, m = pick
        x[j] = c
        changes[j] = c
        if m < thr:
            break
    return {feats[j]: c for j, c in changes.items()}


def fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 4)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    row = int(sys.argv[2])
    feats, X, models = fit_models(header, rows)
    idx = {h: i for i, h in enumerate(header)}
    p0 = probs(models, X[row]) if models else {}
    print(f"Row {row}: current predicted smell probabilities: "
          + ", ".join(f"{g}={p:.2f}" for g, p in p0.items()))
    changes = search(feats, X, models, row)
    changes = {k: fmt(v) for k, v in changes.items()}
    if changes:
        x = X[row].copy()
        for k, v in changes.items():
            x[feats.index(k)] = v
        p1 = probs(models, x)
        print("Smallest change that un-flags it:")
        for k, v in changes.items():
            print(f"  {k}: {fmt(X[row][feats.index(k)])} -> {v}")
        print("Predicted after change: "
              + ", ".join(f"{g}={p:.2f}" for g, p in p1.items()))
    else:
        print("No change found that un-flags this method.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
