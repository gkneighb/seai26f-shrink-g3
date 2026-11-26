import json
import sys

import numpy as np

from ask2 import build, GOALS


def fit_models(X, G):
    from sklearn.ensemble import RandomForestClassifier
    models = []
    for j in range(G.shape[1]):
        known = ~np.isnan(G[:, j])
        y = (G[known, j] > 0).astype(int)
        if known.sum() == 0 or len(set(y)) < 2:
            models.append(float(y[0]) if len(y) else 0.0)
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1,
                                     class_weight="balanced", min_samples_leaf=2)
        clf.fit(X[known], y)
        models.append(clf)
    return models


def risk(models, M):
    out = np.zeros(len(M))
    for m in models:
        if isinstance(m, float):
            p = np.full(len(M), m)
        else:
            p = m.predict_proba(M)[:, 1]
        out = np.maximum(out, p)
    return out


def candidates(col, cur):
    vals = set(np.unique(col).tolist()) if len(np.unique(col)) <= 80 else \
        set(np.quantile(col, np.linspace(0, 1, 81)).tolist())
    vals.add(0.0)
    vals = sorted(v for v in vals if v != cur)
    return vals


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def analyse(path, row):
    header, goal_idx, X, G = build(path)
    feat = [h for i, h in enumerate(header)
            if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]
    n = len(X)
    if not (0 <= row < n):
        print("Row out of range.")
        return {}
    models = fit_models(X, G)
    x0 = X[row].copy()
    base = float(risk(models, x0[None, :])[0])
    actual = G[row]
    print(f"Row {row}: actual labels "
          + ", ".join(f"{GOALS[k] if k < len(GOALS) else k}={actual[k]}" for k in range(len(actual)))
          + f"; model smell probability {base:.2f}")
    thr = min(0.5, base * 0.5) if base < 0.5 else 0.49
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    usable = [j for j, f in enumerate(feat) if not f.startswith("IsStatic")]

    # single-column changes
    best = None
    for j in usable:
        cands = candidates(X[:, j], x0[j])
        if not cands:
            continue
        M = np.tile(x0, (len(cands), 1))
        M[:, j] = cands
        r = risk(models, M)
        for v, rv in zip(cands, r):
            if rv <= thr:
                cost = abs(v - x0[j]) / sd[j]
                if best is None or cost < best[0]:
                    best = (cost, j, v)
    changes = {}
    if best is not None:
        changes[feat[best[1]]] = fmt(best[2])
    else:
        x = x0.copy()
        for _ in range(6):
            bj = None
            for j in usable:
                cands = candidates(X[:, j], x[j])
                if not cands:
                    continue
                M = np.tile(x, (len(cands), 1))
                M[:, j] = cands
                r = risk(models, M)
                k = int(np.argmin(r))
                score = r[k] + 0.01 * abs(cands[k] - x[j]) / sd[j]
                if bj is None or score < bj[0]:
                    bj = (score, j, cands[k], r[k])
            if bj is None:
                break
            x[bj[1]] = bj[2]
            changes[feat[bj[1]]] = fmt(bj[2])
            if bj[3] <= thr:
                break
    if changes:
        print("Smallest change that should un-flag it (Is_LM+ and Is_FE+ both 0):")
        for k, v in changes.items():
            old = x0[feat.index(k)]
            print(f"  {k}: {fmt(old)} -> {v}")
    else:
        print("No change found.")
    return changes


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    changes = analyse(sys.argv[1], int(sys.argv[2]))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
