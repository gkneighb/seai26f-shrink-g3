import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load
from ask2 import build, impute


def num(v):
    v = float(v)
    return int(round(v)) if abs(v - round(v)) < 1e-9 else round(v, 4)


def fit_models(goals, X, Y):
    models = {}
    Xi = impute(X, X)
    for g in goals:
        tr = [i for i in range(len(X)) if Y[g][i] is not None]
        if not tr:
            continue
        yt = np.array([int(Y[g][i] > 0) for i in tr])
        if len(set(yt.tolist())) < 2:
            models[g] = ("const", int(yt[0]))
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1,
                                     min_samples_leaf=2)
        clf.fit(Xi[tr], yt)
        models[g] = ("rf", clf)
    return models, Xi


def probs(models, M):
    out = {}
    for g, (kind, m) in models.items():
        if kind == "const":
            out[g] = np.full(len(M), float(m))
        else:
            out[g] = m.predict_proba(M)[:, 1]
    return out


def recommend(header, rows, r):
    goals, feats, X, Y = build(header, rows)
    models, Xi = fit_models(goals, X, Y)
    x0 = Xi[r].copy()
    p0 = {g: float(v[0]) for g, v in probs(models, x0[None, :]).items()}
    thr = {}
    for g in models:
        if Y[g][r] is not None and Y[g][r] > 0:
            thr[g] = min(0.5, p0[g] * 0.5) if p0[g] > 0 else 0.0
        else:
            thr[g] = 0.5
    flagged_now = any((Y[g][r] or 0) > 0 for g in goals)
    if not flagged_now:
        return {}, p0, flagged_now
    sd = np.nanstd(X, axis=0)
    sd = np.where(sd > 0, sd, 1.0)

    def ok(P, k=None):
        m = np.ones(len(next(iter(P.values()))), dtype=bool)
        for g in models:
            m &= P[g] < thr[g] if thr[g] > 0 else P[g] <= 0
        return m

    cands = []
    for j in range(len(feats)):
        col = X[:, j]
        col = col[~np.isnan(col)]
        if len(col) == 0:
            cands.append(np.array([]))
            continue
        u = np.unique(np.concatenate([np.unique(col) if len(np.unique(col)) <= 60
                                      else np.quantile(col, np.linspace(0, 1, 60)),
                                      [0]]))
        cands.append(u[u != x0[j]])

    # single-feature search
    best = None
    for j in range(len(feats)):
        c = cands[j]
        if len(c) == 0:
            continue
        M = np.tile(x0, (len(c), 1))
        M[:, j] = c
        P = probs(models, M)
        good = ok(P)
        for k in np.where(good)[0]:
            cost = abs(c[k] - x0[j]) / sd[j]
            if best is None or cost < best[0]:
                best = (cost, {j: c[k]})
    if best is not None:
        ch = best[1]
    else:
        # greedy multi-feature
        cur = x0.copy()
        ch = {}
        for _ in range(10):
            P = probs(models, cur[None, :])
            if ok(P)[0]:
                break
            base = sum(P[g][0] for g in models)
            bb = None
            for j in range(len(feats)):
                c = cands[j]
                if len(c) == 0:
                    continue
                M = np.tile(cur, (len(c), 1))
                M[:, j] = c
                Q = probs(models, M)
                tot = sum(Q[g] for g in models)
                gain = base - tot
                cost = np.abs(c - x0[j]) / sd[j] + 0.1
                sc = gain / cost
                k = int(np.argmax(sc))
                if gain[k] > 0 and (bb is None or sc[k] > bb[0]):
                    bb = (sc[k], j, c[k])
            if bb is None:
                break
            cur[bb[1]] = bb[2]
            ch[bb[1]] = bb[2]
    changes = {feats[j]: num(v) for j, v in ch.items()}
    return changes, p0, flagged_now


def main():
    path = sys.argv[1]
    r = int(sys.argv[2])
    header, rows = load(path)
    changes, p0, flagged = recommend(header, rows, r)
    if not flagged:
        print("Row %d is not flagged; no change needed." % r)
    elif not changes:
        print("No input change found that un-flags row %d." % r)
    else:
        print("Smallest change to un-flag row %d (model-based estimate):" % r)
        idx = {h: i for i, h in enumerate(header)}
        for k, v in changes.items():
            old = rows[r][idx[k]] if idx[k] < len(rows[r]) else "?"
            print("  %s: %s -> %s" % (k, old, v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
