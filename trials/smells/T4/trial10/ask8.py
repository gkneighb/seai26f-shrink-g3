import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load
from ask2 import build
from ask5 import feature_names


def fit_models(X, Y):
    models = []
    for j in range(Y.shape[1]):
        known = ~np.isnan(Y[:, j])
        yk = Y[known, j].astype(int)
        if known.sum() == 0 or len(set(yk.tolist())) < 2:
            models.append(("const", int(yk[0]) if len(yk) else 0))
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", n_jobs=1)
        clf.fit(X[known], yk)
        models.append(("rf", clf))
    return models


def risk(models, Z):
    r = np.zeros(len(Z))
    for kind, m in models:
        if kind == "const":
            p = np.full(len(Z), float(m))
        else:
            pr = m.predict_proba(Z)
            p = pr[:, list(m.classes_).index(1)]
        r = np.maximum(r, p)
    return r


def candidates(col, cur):
    u = np.unique(col)
    if len(u) > 60:
        u = np.unique(np.concatenate([np.quantile(col, np.linspace(0, 1, 61)),
                                      [col.min(), col.max(), 0.0]]))
    u = u[u != cur]
    return u


def find(path, row):
    header, rows = load(path)
    X, Y, _ = build(header, rows)
    names = [h for _, h in feature_names(header)]
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    models = fit_models(X, Y)
    x0 = X[row].copy()
    base = risk(models, x0[None, :])[0]
    if base < 0.5:
        return names, x0, {}, base, base
    cur = x0.copy()
    changes = {}
    for _ in range(8):
        best = None
        for c in range(X.shape[1]):
            cands = candidates(X[:, c], cur[c])
            if len(cands) == 0:
                continue
            Z = np.tile(cur, (len(cands), 1))
            Z[:, c] = cands
            r = risk(models, Z)
            ok = np.where(r < 0.5)[0]
            if len(ok):
                cost = np.abs(cands[ok] - x0[c]) / sd[c]
                k = ok[np.argmin(cost)]
                key = (0, cost.min())
            else:
                k = int(np.argmin(r))
                key = (1, r[k])
            if best is None or key < best[0]:
                best = (key, c, cands[k])
        if best is None:
            break
        _, c, v = best
        cur[c] = v
        changes[c] = float(v)
        if risk(models, cur[None, :])[0] < 0.5:
            break
    out = {}
    for c, v in changes.items():
        out[names[c]] = int(v) if float(v).is_integer() else round(v, 4)
    return names, x0, out, base, risk(models, cur[None, :])[0]


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    names, x0, out, base, after = find(path, row)
    if not out:
        print(f"Row {row}: the model already predicts no smell (risk {base:.2f}); no change needed.")
    else:
        print(f"Row {row}: predicted smell risk {base:.2f}. Smallest change found to un-flag it "
              f"(risk after {after:.2f}):")
        for k, v in out.items():
            old = x0[names.index(k)]
            print(f"- change {k}: {old:g} -> {v}")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
